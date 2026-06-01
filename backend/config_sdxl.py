"""
config_sdxl.py - SDXL LoRA 학습 설정 (실험적, 3단계)

⚠️ 8GB(RTX 4060) 경고: SDXL LoRA *학습*은 8GB에서 한계다. 512px·rank8·batch1·
gradient checkpointing·8bit-Adam·fp16를 모두 켜도 보통 10~12GB가 필요하다
(웹 조사 기준). 본 설정은 "최대한 쥐어짜는" 실험 모드이며 OOM이 날 수 있다.
8GB에서 확실히 도는 경로는 SD1.5 LoRA(config.py)다.
"""

import os
from dataclasses import dataclass
from typing import Optional, Tuple

# 실제 SDXL 베이스 (학습 시 ~13GB 다운로드). 8GB 학습은 실험적.
DEFAULT_SDXL_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
# SDXL VAE는 fp16에서 NaN → fp16-fix VAE 또는 fp32 VAE 사용. None이면 base의 VAE를 fp32로.
DEFAULT_SDXL_VAE_FIX = "madebyollin/sdxl-vae-fp16-fix"


@dataclass
class SDXLLoRAConfig:
    # ── 모델 ──
    pretrained_model_name_or_path: str = DEFAULT_SDXL_MODEL
    pretrained_vae_model_name_or_path: Optional[str] = None  # None=base VAE를 fp32로
    revision: Optional[str] = None

    # ── 데이터 ──
    instance_data_dir: str = "./data/instance_images"
    output_dir: str = "./outputs/sdxl_run"
    use_captions: bool = True
    instance_prompt: str = "a photo of sks subject"

    # ── 이미지 ──
    resolution: int = 512          # SDXL 네이티브는 1024지만 8GB 위해 512
    center_crop: bool = True
    random_flip: bool = False

    # ── 학습 ──
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_workers: int = 2
    max_train_steps: int = 1000
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 50
    max_grad_norm: float = 1.0
    snr_gamma: Optional[float] = None

    # ── 어댑터 (LoRA / LoHa / LoKr; UNet + 선택적 Text Encoder 2개) ──
    adapter_type: str = "lora"     # "lora" | "loha" | "lokr"
    lora_rank: int = 8             # 8GB: rank<=8 권장
    lora_alpha: int = 8
    lora_dropout: float = 0.0      # peft: lora=lora_dropout, lyco=module_dropout
    rank_dropout: float = 0.0      # LyCORIS 전용
    lokr_decompose_factor: int = -1  # LoKr 분해 인자(-1=auto)
    # SDXL은 텍스트 인코더가 2개(CLIPTextModel + WithProjection) → 둘 다 어댑터 주입
    train_text_encoder: bool = False  # ⚠️ 8GB에서 TE LoRA는 OOM 위험 가중
    text_encoder_lr: float = 5e-5
    lora_target_modules: Tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")
    lora_te_target_modules: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")

    # ── 검증 ──
    validation_prompt: Optional[str] = None
    num_validation_images: int = 2
    validation_steps: int = 250

    # ── 체크포인트 ──
    checkpointing_steps: int = 250
    checkpoints_total_limit: int = 2

    # ── 8GB 최적화 ──
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    use_8bit_adam: bool = True
    enable_vae_slicing: bool = True
    enable_xformers: bool = True

    seed: int = 42

    def __post_init__(self):
        if not isinstance(self.lora_target_modules, tuple):
            self.lora_target_modules = tuple(self.lora_target_modules)
        if not isinstance(self.lora_te_target_modules, tuple):
            self.lora_te_target_modules = tuple(self.lora_te_target_modules)
        if self.validation_prompt is None:
            self.validation_prompt = self.instance_prompt
        os.makedirs(self.instance_data_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


def sdxl_preset(name: str = "default") -> SDXLLoRAConfig:
    c = SDXLLoRAConfig()
    if name == "fast":
        c.max_train_steps = 50
        c.validation_steps = 25
        c.checkpointing_steps = 25
        c.lr_warmup_steps = 0
    return c


def validate_sdxl(config: SDXLLoRAConfig) -> bool:
    errors = []
    if not os.path.isdir(config.instance_data_dir):
        errors.append(f"Instance data dir not found: {config.instance_data_dir}")
    else:
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        imgs = [f for f in os.listdir(config.instance_data_dir) if f.lower().endswith(exts)]
        if len(imgs) < 3:
            errors.append(f"Need >=3 images, found {len(imgs)}")
    if config.adapter_type not in ("lora", "loha", "lokr"):
        errors.append(f"adapter_type must be lora|loha|lokr, got {config.adapter_type}")
    if config.max_train_steps <= 0:
        errors.append("max_train_steps must be > 0")
    if config.resolution > 768:
        errors.append("8GB에서 resolution>768은 거의 확실히 OOM. 512 권장")
    if errors:
        print("Configuration errors:")
        for e in errors:
            print(f"  - {e}")
        return False
    # 경고(차단 아님): TE LoRA / LyCORIS는 SDXL 8GB에서 OOM 위험을 키운다.
    if config.train_text_encoder:
        print("  ⚠️ SDXL + train_text_encoder: 텍스트 인코더 2개에 어댑터 주입 → "
              "8GB에서 OOM 위험이 크게 증가한다.")
    if config.adapter_type != "lora":
        print(f"  ⚠️ SDXL + {config.adapter_type}: LyCORIS 어댑터는 추론 시 "
              "PEFT 네이티브 경로로 로드된다(load_lora_weights 미지원).")
    return True
