"""Training job routes (LoRA / LyCORIS / SDXL)."""

from __future__ import annotations

import asyncio
import shutil

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from .. import settings
from ..concurrency import require_gpu_free
from ..event_log import sse_frame, tail_jsonl
from ..job_manager import JobManager
from ..paths import UnsafePathError, safe_component
from ..schemas import JobList, JobState, OkResponse, TrainStartRequest
from .datasets import dataset_images_path

router = APIRouter(prefix="/train", tags=["train"])

MIN_INSTANCE_IMAGES = 3


def _manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def _build_training_config(req: TrainStartRequest) -> dict:
    """Map the API request to a LoRAConfig/SDXLLoRAConfig-compatible dict."""
    try:
        images_path = dataset_images_path(req.dataset_id)
    except UnsafePathError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"invalid dataset_id: {e}")
    if not images_path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"dataset {req.dataset_id} has no images dir")

    image_count = sum(1 for p in images_path.iterdir()
                      if p.is_file() and p.suffix.lower() in settings.ALLOWED_IMAGE_SUFFIXES)
    if image_count < MIN_INSTANCE_IMAGES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"dataset has {image_count} images; need at least {MIN_INSTANCE_IMAGES}")
    if req.resolution % 8 != 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "resolution must be a multiple of 8")

    steps = req.max_train_steps
    base_model = req.pretrained_model_name_or_path or (
        settings.DEFAULT_SDXL_MODEL if req.arch == "sdxl" else settings.DEFAULT_PRETRAINED)

    if req.arch == "sdxl":
        # SDXLLoRAConfig fields — TE LoRA + LyCORIS(LoHa/LoKr) 지원
        cfg = {
            "pretrained_model_name_or_path": base_model,
            "instance_data_dir": str(images_path),
            "instance_prompt": req.instance_prompt,
            "use_captions": req.use_captions,
            "resolution": req.resolution,
            "max_train_steps": steps,
            "learning_rate": req.learning_rate,
            "adapter_type": req.adapter_type,
            "lora_rank": req.lora_rank,
            "lora_alpha": req.lora_alpha,
            "lokr_decompose_factor": req.lokr_decompose_factor,
            "train_text_encoder": req.train_text_encoder,
            # 참고: SDXL 트레이너는 snr_gamma 미적용 (SD1.5만 지원)
            "mixed_precision": req.mixed_precision,
            "validation_steps": max(100, steps // 4) if steps >= 100 else steps,
            "checkpointing_steps": max(100, steps // 4) if steps >= 100 else steps,
            "seed": req.seed,
        }
        return cfg

    # SD1.5 LoRAConfig fields
    cfg = {
        "pretrained_model_name_or_path": base_model,
        "instance_data_dir": str(images_path),
        "instance_prompt": req.instance_prompt,
        "class_prompt": req.class_prompt or "a photo of subject",
        "use_captions": req.use_captions,
        "resolution": req.resolution,
        "max_train_steps": steps,
        "learning_rate": req.learning_rate,
        "adapter_type": req.adapter_type,
        "lora_rank": req.lora_rank,
        "lora_alpha": req.lora_alpha,
        "lokr_decompose_factor": req.lokr_decompose_factor,
        "train_text_encoder": req.train_text_encoder,
        "with_prior_preservation": req.with_prior_preservation,
        "snr_gamma": req.snr_gamma,
        "mixed_precision": req.mixed_precision,
        "validation_steps": max(100, steps // 4) if steps >= 100 else steps,
        "checkpointing_steps": max(100, steps // 4) if steps >= 100 else steps,
        "seed": req.seed,
        "num_workers": 2,
    }
    return cfg


@router.post("", response_model=JobState)
async def start_training(req: TrainStartRequest, request: Request) -> JobState:
    require_gpu_free(request)
    cfg = _build_training_config(req)
    state = _manager(request).start(cfg, dataset_id=req.dataset_id,
                                    arch=req.arch, adapter_type=req.adapter_type)
    return JobState(**_normalize_state(state))


@router.get("", response_model=JobList)
async def list_jobs(request: Request) -> JobList:
    jobs = [JobState(**_normalize_state(s)) for s in _manager(request).list_jobs()]
    return JobList(jobs=jobs)


@router.get("/{job_id}", response_model=JobState)
async def get_job(job_id: str, request: Request) -> JobState:
    manager = _manager(request)
    try:
        jid = safe_component(job_id)
    except UnsafePathError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    manager.reap_finished()
    state = manager.read_state(jid)
    if not state:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return JobState(**_normalize_state(state))


@router.delete("/{job_id}", response_model=OkResponse)
async def delete_job(job_id: str, request: Request) -> OkResponse:
    manager = _manager(request)
    try:
        jid = safe_component(job_id)
    except UnsafePathError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    manager.reap_finished()
    if manager.is_alive(jid):
        raise HTTPException(status.HTTP_409_CONFLICT, "job is still running; stop it first")
    if not manager.read_state(jid):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    jd = manager.job_dir(jid)
    if jd.exists():
        shutil.rmtree(jd)
    return OkResponse()


@router.post("/{job_id}/stop", response_model=JobState)
async def stop_job(job_id: str, request: Request) -> JobState:
    manager = _manager(request)
    try:
        jid = safe_component(job_id)
    except UnsafePathError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    if not manager.read_state(jid):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return JobState(**_normalize_state(manager.stop(jid)))


@router.get("/{job_id}/events")
async def job_events(job_id: str, request: Request) -> StreamingResponse:
    manager = _manager(request)
    try:
        jid = safe_component(job_id)
    except UnsafePathError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    if not manager.read_state(jid):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    event_log = manager.event_log_path(jid)

    async def event_stream():
        yield ": stream open\n\n"
        try:
            async for record in tail_jsonl(event_log, is_job_alive=lambda: manager.is_alive(jid)):
                if record.get("type") == "__heartbeat__":
                    yield ": heartbeat\n\n"
                    continue
                if record.get("type") == "step":
                    manager.update_state(jid, latest_step=record.get("step"),
                                         latest_loss=record.get("loss"))
                yield sse_frame(record, event=record.get("type"))
                if await request.is_disconnected():
                    break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            yield sse_frame({"type": "error", "error": str(e)}, event="error")

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


def _normalize_state(s: dict) -> dict:
    fields = {"id", "status", "created_at", "started_at", "finished_at", "pid",
              "return_code", "error", "dataset_id", "arch", "adapter_type",
              "output_dir", "event_log", "max_train_steps", "latest_step", "latest_loss"}
    return {k: s.get(k) for k in fields if k in s or k in {"id", "status", "created_at"}}
