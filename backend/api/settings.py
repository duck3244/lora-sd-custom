"""API-layer runtime settings. Dependency-free (no torch) so the API process
starts in sub-second. Paths are env-overridable for tests/deployment."""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(var: str, default: Path) -> Path:
    raw = os.environ.get(var)
    return Path(raw).resolve() if raw else default.resolve()


BACKEND_DIR: Path = Path(__file__).resolve().parents[1]
PROJECT_ROOT: Path = BACKEND_DIR.parent

DATA_ROOT: Path = _env_path("LORASD_API_DATA_ROOT", BACKEND_DIR / "api" / "data")
DATASETS_DIR: Path = DATA_ROOT / "datasets"
JOBS_DIR: Path = DATA_ROOT / "jobs"
INFERENCE_DIR: Path = DATA_ROOT / "inference"

# CLI 등 웹 API 밖에서 학습해 저장한 어댑터 디렉토리(예: outputs/<name>/)도
# 모델 목록·추론에 노출한다. 각 하위 디렉토리에 adapter_meta.json 또는
# pytorch_lora_weights.safetensors / adapter_unet.safetensors 가 있으면 모델로 인식.
EXTERNAL_MODELS_DIR: Path = _env_path("LORASD_EXTERNAL_MODELS_DIR", PROJECT_ROOT / "outputs")

TRAIN_WORKER_MODULE = "backend.api.workers.train_worker"
INFER_WORKER_MODULE = "backend.api.workers.infer_worker"

# 기본 베이스 모델: 캐시된 sd-v1-4(스모크용). 운영은 sd-v1-5 미러 권장.
DEFAULT_PRETRAINED = os.environ.get("LORASD_DEFAULT_PRETRAINED", "CompVis/stable-diffusion-v1-4")
DEFAULT_SDXL_MODEL = os.environ.get(
    "LORASD_DEFAULT_SDXL", "stabilityai/stable-diffusion-xl-base-1.0")

CORS_ORIGINS = os.environ.get(
    "LORASD_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

MAX_UPLOAD_BYTES = int(os.environ.get("LORASD_MAX_UPLOAD_BYTES", 50 * 1024 * 1024))
ALLOWED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")
# 캡션 텍스트 페어도 데이터셋에 업로드 허용 (스타일 LoRA)
ALLOWED_CAPTION_SUFFIXES = (".txt",)


def ensure_dirs() -> None:
    for p in (DATA_ROOT, DATASETS_DIR, JOBS_DIR, INFERENCE_DIR):
        p.mkdir(parents=True, exist_ok=True)
