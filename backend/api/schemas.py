"""Pydantic request/response schemas for the HTTP layer."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

AdapterType = Literal["lora", "loha", "lokr"]
Arch = Literal["sd15", "sdxl"]


# ---------- GPU ----------

class GPUInfo(BaseModel):
    available: bool
    name: Optional[str] = None
    driver_version: Optional[str] = None
    memory_total_mb: Optional[int] = None
    memory_used_mb: Optional[int] = None
    memory_free_mb: Optional[int] = None
    utilization_percent: Optional[int] = None
    temperature_c: Optional[int] = None
    error: Optional[str] = None


# ---------- Datasets ----------

class DatasetInfo(BaseModel):
    id: str
    name: str
    image_count: int
    caption_count: int = 0
    total_bytes: int
    created_at: float


class DatasetList(BaseModel):
    datasets: List[DatasetInfo]


class DatasetCreateResponse(BaseModel):
    id: str
    name: str


class DatasetUploadResponse(BaseModel):
    id: str
    added: List[str]
    skipped: List[str]
    image_count: int


# ---------- Training ----------

Preset = Literal["style", "character", "object", "fast", "style_loha", "character_lokr"]


class TrainStartRequest(BaseModel):
    dataset_id: str = Field(..., description="Registered dataset id")
    arch: Arch = "sd15"
    adapter_type: AdapterType = "lora"
    preset: Optional[Preset] = None
    instance_prompt: str = "a photo of sks subject"
    class_prompt: Optional[str] = None
    use_captions: bool = True
    train_text_encoder: bool = False
    max_train_steps: int = Field(1000, ge=1, le=5000)
    learning_rate: float = Field(1e-4, gt=0, le=1e-2)
    resolution: int = Field(512, ge=64, le=1024)
    lora_rank: int = Field(16, ge=1, le=128)
    lora_alpha: int = Field(16, ge=1, le=128)
    lokr_decompose_factor: int = Field(-1, ge=-1, le=64)
    mixed_precision: Literal["no", "fp16", "bf16"] = "fp16"
    with_prior_preservation: bool = False
    snr_gamma: Optional[float] = Field(None, ge=0.0, le=20.0)
    seed: int = 42
    pretrained_model_name_or_path: Optional[str] = None


class JobState(BaseModel):
    id: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    pid: Optional[int] = None
    return_code: Optional[int] = None
    error: Optional[str] = None
    dataset_id: Optional[str] = None
    arch: Optional[str] = None
    adapter_type: Optional[str] = None
    output_dir: Optional[str] = None
    event_log: Optional[str] = None
    max_train_steps: Optional[int] = None
    latest_step: Optional[int] = None
    latest_loss: Optional[float] = None


class JobList(BaseModel):
    jobs: List[JobState]


# ---------- Models ----------

class ModelInfo(BaseModel):
    id: str
    job_id: Optional[str] = None
    path: str
    kind: Literal["lora", "loha", "lokr"]
    arch: str = "sd15"
    base_model: Optional[str] = None
    created_at: float


class ModelList(BaseModel):
    models: List[ModelInfo]


# ---------- Inference ----------

class InferRequest(BaseModel):
    model_id: str = Field(..., description="Model id from /api/models")
    prompts: List[str] = Field(..., min_length=1, max_length=8)
    negative_prompt: Optional[str] = None
    num_inference_steps: int = Field(30, ge=1, le=150)
    guidance_scale: float = Field(7.5, ge=0.0, le=30.0)
    height: int = Field(512, ge=64, le=1024)
    width: int = Field(512, ge=64, le=1024)
    num_images_per_prompt: int = Field(1, ge=1, le=4)
    lora_scale: float = Field(1.0, ge=0.0, le=2.0)
    seed: Optional[int] = None


class InferJobState(BaseModel):
    id: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    model_id: str
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    pid: Optional[int] = None
    return_code: Optional[int] = None
    error: Optional[str] = None
    output_dir: Optional[str] = None
    event_log: Optional[str] = None
    prompts: List[str] = []
    images: List[str] = Field(default_factory=list)
    total_images: int = 0


class InferJobList(BaseModel):
    jobs: List[InferJobState]


# ---------- Generic ----------

class OkResponse(BaseModel):
    ok: bool = True
