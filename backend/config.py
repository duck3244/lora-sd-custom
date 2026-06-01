"""
config.py - SD 1.5 LoRA 학습 설정
RTX 4060 8GB VRAM 최적화. LoRA 전용(풀 파인튜닝 없음).

DreamBooth 풀 파인튜닝(lr=1e-6)과 달리 LoRA는 학습 파라미터가 적어 훨씬 높은
LR을 쓴다 — 스타일 1e-4 / 캐릭터·얼굴 5e-5 (웹 권장치 반영).
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Tuple


# SD1.5 원본(runwayml)은 HF에서 내려갔으므로 유지보수되는 미러를 기본값으로 사용
DEFAULT_BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


@dataclass
class LoRAConfig:
    """SD 1.5 LoRA 학습 설정"""

    # ── 모델 ──────────────────────────────────────────────
    pretrained_model_name_or_path: str = DEFAULT_BASE_MODEL
    revision: Optional[str] = None

    # ── 데이터 ────────────────────────────────────────────
    instance_data_dir: str = "./data/instance_images"
    class_data_dir: str = "./data/class_images"
    output_dir: str = "./outputs/lora_run"
    # 이미지별 `같은이름.txt` 캡션이 있으면 사용(스타일 LoRA), 없으면 instance_prompt 사용
    use_captions: bool = True

    # ── 프롬프트 ──────────────────────────────────────────
    instance_prompt: str = "a photo of sks subject"
    class_prompt: str = "a photo of subject"

    # ── 이미지 ────────────────────────────────────────────
    resolution: int = 512          # SD1.5 표준. 8GB에서 안정적
    center_crop: bool = True
    random_flip: bool = False      # 비대칭 캐릭터엔 False 권장

    # ── 학습 ──────────────────────────────────────────────
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_workers: int = 2
    max_train_steps: int = 1000
    learning_rate: float = 1e-4            # UNet LoRA LR (스타일 기본값)
    text_encoder_lr: float = 5e-5          # TE LoRA LR (train_text_encoder=True일 때)
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 50
    max_grad_norm: float = 1.0
    snr_gamma: Optional[float] = None      # Min-SNR 가중(예: 5.0). None이면 비활성

    # ── 어댑터 (LoRA / LyCORIS) ──────────────────────────
    # "lora"  : 표준 LoRA (diffusers/WebUI 호환 safetensors)
    # "loha"  : LyCORIS LoHa (Hadamard product) — 적은 파라미터로 표현력↑
    # "lokr"  : LyCORIS LoKr (Kronecker product) — 매우 작은 어댑터
    adapter_type: str = "lora"
    lora_rank: int = 16                    # 스타일 16, 캐릭터 32~64
    lora_alpha: int = 16                   # 보통 rank와 동일
    lora_dropout: float = 0.0              # peft: lora=lora_dropout, lyco=module_dropout
    rank_dropout: float = 0.0              # LyCORIS 전용
    lokr_decompose_factor: int = -1        # LoKr 분해 인자(-1=auto). 8/16 등 지정 가능
    train_text_encoder: bool = False       # CLIP 텍스트 인코더에도 어댑터 주입
    lora_target_modules: Tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")
    lora_te_target_modules: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")

    # ── Prior preservation (선택) ─────────────────────────
    with_prior_preservation: bool = False
    prior_loss_weight: float = 1.0
    num_class_images: int = 100

    # ── 검증 ──────────────────────────────────────────────
    validation_prompt: Optional[str] = None   # None이면 instance_prompt 사용
    num_validation_images: int = 2
    validation_steps: int = 250

    # ── 체크포인트 ────────────────────────────────────────
    checkpointing_steps: int = 250
    checkpoints_total_limit: int = 3
    resume_from_checkpoint: Optional[str] = None

    # ── 8GB VRAM 최적화 ───────────────────────────────────
    mixed_precision: str = "fp16"          # "fp16" | "bf16" | "no"
    gradient_checkpointing: bool = True
    use_8bit_adam: bool = True
    enable_vae_slicing: bool = True
    enable_xformers: bool = True           # 불가 시 SDPA로 자동 fallback

    # ── 기타 ──────────────────────────────────────────────
    seed: int = 42

    def __post_init__(self):
        # JSON 역직렬화 후 list로 올 수 있어 tuple로 강제
        if not isinstance(self.lora_target_modules, tuple):
            self.lora_target_modules = tuple(self.lora_target_modules)
        if not isinstance(self.lora_te_target_modules, tuple):
            self.lora_te_target_modules = tuple(self.lora_te_target_modules)

        if self.validation_prompt is None:
            self.validation_prompt = self.instance_prompt

        os.makedirs(self.instance_data_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        if self.with_prior_preservation:
            os.makedirs(self.class_data_dir, exist_ok=True)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


class Presets:
    """용도별 LoRA 프리셋 (웹 권장 하이퍼파라미터 반영)"""

    @staticmethod
    def style() -> LoRAConfig:
        """스타일 LoRA — 캡션 데이터셋, 높은 LR, rank 16"""
        c = LoRAConfig()
        c.use_captions = True
        c.instance_prompt = "in sks style"
        c.learning_rate = 1e-4
        c.lr_scheduler = "cosine"
        c.lora_rank = 16
        c.lora_alpha = 16
        c.max_train_steps = 1500
        return c

    @staticmethod
    def character() -> LoRAConfig:
        """캐릭터/얼굴 LoRA — 낮은 LR, 높은 rank, TE LoRA, 더 긴 학습"""
        c = LoRAConfig()
        c.use_captions = False
        c.instance_prompt = "a photo of sks person"
        c.class_prompt = "a photo of person"
        c.learning_rate = 5e-5
        c.text_encoder_lr = 2.5e-5
        c.train_text_encoder = True
        c.lora_rank = 32
        c.lora_alpha = 32
        c.max_train_steps = 1800
        c.random_flip = True
        return c

    @staticmethod
    def object() -> LoRAConfig:
        """사물 LoRA"""
        c = LoRAConfig()
        c.use_captions = False
        c.instance_prompt = "a photo of sks object"
        c.class_prompt = "a photo of object"
        c.learning_rate = 1e-4
        c.lora_rank = 16
        c.lora_alpha = 16
        c.max_train_steps = 1200
        return c

    @staticmethod
    def fast() -> LoRAConfig:
        """빠른 스모크 테스트용"""
        c = LoRAConfig()
        c.resolution = 512
        c.max_train_steps = 50
        c.validation_steps = 25
        c.checkpointing_steps = 25
        c.lr_warmup_steps = 0
        return c

    @staticmethod
    def style_loha() -> LoRAConfig:
        """LyCORIS LoHa 스타일 — LoRA보다 적은 파라미터로 표현력 확보"""
        c = Presets.style()
        c.adapter_type = "loha"
        return c

    @staticmethod
    def character_lokr() -> LoRAConfig:
        """LyCORIS LoKr 캐릭터 — 매우 작은 어댑터 파일"""
        c = Presets.character()
        c.adapter_type = "lokr"
        c.lokr_decompose_factor = 8
        return c


PRESETS = {
    "style": Presets.style,
    "character": Presets.character,
    "object": Presets.object,
    "fast": Presets.fast,
    "style_loha": Presets.style_loha,
    "character_lokr": Presets.character_lokr,
}


def validate_config(config: LoRAConfig) -> bool:
    """설정 유효성 검증"""
    errors = []

    if not os.path.isdir(config.instance_data_dir):
        errors.append(f"Instance data dir not found: {config.instance_data_dir}")
    else:
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        imgs = [f for f in os.listdir(config.instance_data_dir) if f.lower().endswith(exts)]
        if len(imgs) < 3:
            errors.append(f"Need >=3 images (15~50 권장), found {len(imgs)}")

    if config.learning_rate <= 0:
        errors.append("learning_rate must be > 0")
    if config.max_train_steps <= 0:
        errors.append("max_train_steps must be > 0")
    if config.lora_rank <= 0:
        errors.append("lora_rank must be > 0")
    if config.train_batch_size > 1 and config.resolution > 512:
        errors.append("8GB VRAM: batch_size=1 + resolution<=512 권장")
    if config.mixed_precision not in ("fp16", "bf16", "no"):
        errors.append(f"invalid mixed_precision: {config.mixed_precision}")
    if config.adapter_type not in ("lora", "loha", "lokr"):
        errors.append(f"invalid adapter_type: {config.adapter_type} (lora/loha/lokr)")

    if errors:
        print("Configuration errors:")
        for e in errors:
            print(f"  - {e}")
        return False
    return True


if __name__ == "__main__":
    cfg = Presets.style()
    print("Style LoRA preset:")
    for k, v in cfg.to_dict().items():
        print(f"  {k} = {v}")
