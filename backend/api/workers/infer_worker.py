"""Subprocess entry point for inference.

    python -m backend.api.workers.infer_worker \\
        --request req.json --event-log events.jsonl --output-dir out/

request JSON: base_model, model_path, adapter_type (lora|loha|lokr), arch
(sd15|sdxl), prompts, negative_prompt, num_inference_steps, guidance_scale,
height, width, num_images_per_prompt, lora_scale, seed.

Events: started / image / completed / error (JSONL for SSE tailing).
"""

import sys

import os as _os
if _os.environ.get("LORASD_ENABLE_XFORMERS", "0") != "1":
    sys.modules["xformers"] = None
    sys.modules["xformers.ops"] = None

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

_THIS = Path(__file__).resolve()
_BACKEND_DIR = _THIS.parents[2]
_PROJECT_ROOT = _BACKEND_DIR.parent
for p in (str(_PROJECT_ROOT), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _emit(event_log: str, **fields: Any) -> None:
    try:
        Path(event_log).parent.mkdir(parents=True, exist_ok=True)
        with open(event_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **fields}, ensure_ascii=False) + "\n")
            f.flush()
    except Exception:
        pass


def _slug(text: str, limit: int = 40) -> str:
    keep = [c if (c.isalnum() or c in "-_") else ("_" if c == " " else "") for c in text]
    return ("".join(keep).strip("_-") or "img")[:limit]


def _build_pipeline(req, dtype):
    """Return (pipe, extra_kwargs). Routes by arch + adapter_type."""
    arch = req.get("arch", "sd15")
    adapter_type = req.get("adapter_type", "lora")
    base_model = req["base_model"]
    model_path = req["model_path"]
    lora_scale = float(req.get("lora_scale", 1.0))

    import infer  # load_meta is shared across arches

    if arch == "sdxl":
        # reuse infer_sdxl.attach_adapter_sdxl (lora + loha/lokr, 2 TE 라우팅)
        from diffusers import StableDiffusionXLPipeline
        import infer_sdxl
        pipe = StableDiffusionXLPipeline.from_pretrained(base_model, torch_dtype=dtype)
        meta = infer.load_meta(Path(model_path))
        meta.setdefault("adapter_type", adapter_type)
        extra = infer_sdxl.attach_adapter_sdxl(pipe, Path(model_path), meta, lora_scale, dtype)
        return pipe, extra

    # SD1.5: reuse infer.attach_adapter (handles lora + loha/lokr routing)
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    meta = infer.load_meta(Path(model_path))
    meta.setdefault("adapter_type", adapter_type)
    extra = infer.attach_adapter(pipe, Path(model_path), meta, lora_scale, dtype)
    return pipe, extra


def main() -> int:
    ap = argparse.ArgumentParser(description="LoRA/LyCORIS/SDXL inference worker")
    ap.add_argument("--request", required=True)
    ap.add_argument("--event-log", dest="event_log", required=True)
    ap.add_argument("--output-dir", dest="output_dir", required=True)
    args = ap.parse_args()

    try:
        with open(args.request, "r", encoding="utf-8") as f:
            req = json.load(f)
    except Exception as e:
        _emit(args.event_log, type="error", error=str(e), error_type=type(e).__name__)
        traceback.print_exc()
        return 2

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = req["prompts"]
    negative_prompt = req.get("negative_prompt") or None
    steps = int(req.get("num_inference_steps", 30))
    guidance = float(req.get("guidance_scale", 7.5))
    height = int(req.get("height", 512))
    width = int(req.get("width", 512))
    n_per = int(req.get("num_images_per_prompt", 1))
    seed = req.get("seed")
    total = len(prompts) * n_per

    _emit(args.event_log, type="started", model_path=req["model_path"],
          adapter_type=req.get("adapter_type"), arch=req.get("arch"),
          prompts=prompts, total=total)

    try:
        import torch
    except Exception as e:
        _emit(args.event_log, type="error", error=str(e), error_type=type(e).__name__)
        traceback.print_exc()
        return 3

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        pipe, extra = _build_pipeline(req, dtype)
        pipe = pipe.to(device)
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass
        pipe.set_progress_bar_config(disable=True)
    except Exception as e:
        _emit(args.event_log, type="error", error=str(e), error_type=type(e).__name__)
        traceback.print_exc()
        return 4

    index = 0
    start_t = time.time()
    try:
        for pi, prompt in enumerate(prompts):
            for _ in range(n_per):
                this_seed = (int(seed) + index) if seed is not None else int(time.time() * 1000) & 0xFFFFFFFF
                gen = torch.Generator(device=device).manual_seed(this_seed)
                image = pipe(prompt=prompt, negative_prompt=negative_prompt,
                             num_inference_steps=steps, guidance_scale=guidance,
                             height=height, width=width, generator=gen, **extra).images[0]
                filename = f"{index:03d}_{_slug(prompt)}_{this_seed}.png"
                image.save(output_dir / filename)
                index += 1
                _emit(args.event_log, type="image", index=index, total=total,
                      filename=filename, prompt=prompt, prompt_index=pi, seed=this_seed,
                      elapsed=time.time() - start_t)
                if device == "cuda":
                    torch.cuda.empty_cache()
        _emit(args.event_log, type="completed", total=index, elapsed=time.time() - start_t)
        return 0
    except KeyboardInterrupt:
        _emit(args.event_log, type="cancelled", reason="interrupted")
        return 130
    except Exception as e:
        _emit(args.event_log, type="error", error=str(e), error_type=type(e).__name__)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
