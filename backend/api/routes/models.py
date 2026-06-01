"""Model (trained adapter) listing. A "model" is the output/ dir of a completed
job. Kind/arch are read from adapter_meta.json; falls back to file probing."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import APIRouter

from .. import settings
from ..schemas import ModelInfo, ModelList
from ..state import read_json

router = APIRouter(prefix="/models", tags=["models"])


def _probe(dir_path: Path) -> Optional[Tuple[str, str, Optional[str]]]:
    """Return (kind, arch, base_model) or None. Prefers adapter_meta.json."""
    meta = read_json(dir_path / "adapter_meta.json")
    if meta:
        return (meta.get("adapter_type", "lora"), meta.get("arch", "sd15"), meta.get("base_model"))
    # Fallback by file presence (older runs without meta)
    if (dir_path / "pytorch_lora_weights.safetensors").exists():
        return ("lora", "sd15", None)
    if (dir_path / "adapter_unet.safetensors").exists():
        return ("loha", "sd15", None)  # loha/lokr indistinguishable without meta
    return None


def _model_from_job(jd: Path) -> Optional[ModelInfo]:
    state = read_json(jd / "state.json")
    if not state or state.get("status") != "completed":
        return None
    out_dir = jd / "output"
    probed = _probe(out_dir)
    if probed is None:
        return None
    kind, arch, base_model = probed
    return ModelInfo(id=state["id"], job_id=state["id"], path=str(out_dir), kind=kind,
                     arch=arch, base_model=base_model,
                     created_at=state.get("finished_at") or state.get("created_at", 0))


def _model_from_external(dir_path: Path) -> Optional[ModelInfo]:
    """outputs/<name>/ 처럼 웹 API 밖에서 저장된 어댑터 디렉토리를 모델로 인식.
    id는 디렉토리 이름, job_id는 None(외부 모델 표시)."""
    probed = _probe(dir_path)
    if probed is None:
        return None
    kind, arch, base_model = probed
    try:
        created = dir_path.stat().st_mtime
    except OSError:
        created = 0
    return ModelInfo(id=dir_path.name, job_id=None, path=str(dir_path), kind=kind,
                     arch=arch, base_model=base_model, created_at=created)


@router.get("", response_model=ModelList)
async def list_models() -> ModelList:
    settings.ensure_dirs()
    out: List[ModelInfo] = []
    seen_ids = set()
    for jd in sorted(settings.JOBS_DIR.iterdir()) if settings.JOBS_DIR.exists() else []:
        if not jd.is_dir():
            continue
        m = _model_from_job(jd)
        if m:
            out.append(m)
            seen_ids.add(m.id)
    # 외부(CLI 등) 저장 모델 — id(디렉토리명)가 job과 겹치지 않을 때만 추가
    ext_dir = settings.EXTERNAL_MODELS_DIR
    for d in sorted(ext_dir.iterdir()) if ext_dir.exists() else []:
        if not d.is_dir() or d.name in seen_ids:
            continue
        try:
            from ..paths import safe_component
            safe_component(d.name)
        except Exception:
            continue  # id로 쓸 수 없는 이름은 건너뜀
        m = _model_from_external(d)
        if m:
            out.append(m)
            seen_ids.add(m.id)
    out.sort(key=lambda m: m.created_at, reverse=True)
    return ModelList(models=out)


def resolve_model(model_id: str) -> Optional[ModelInfo]:
    from ..paths import UnsafePathError, safe_component
    try:
        mid = safe_component(model_id)
    except UnsafePathError:
        return None
    jd = settings.JOBS_DIR / mid
    if jd.is_dir():
        m = _model_from_job(jd)
        if m:
            return m
    # 외부 저장 모델로 폴백
    ed = settings.EXTERNAL_MODELS_DIR / mid
    if ed.is_dir():
        return _model_from_external(ed)
    return None
