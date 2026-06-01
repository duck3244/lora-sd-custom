"""
model.py - SD 1.5 LoRA 모델 관리
컴포넌트 로딩, LoRA 어댑터 주입(UNet + 선택적 Text Encoder), 8GB 최적화,
diffusers 호환 safetensors 어댑터 저장.
"""

import gc
from pathlib import Path
from typing import List, Optional

import torch
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer

from config import LoRAConfig


def make_peft_config(adapter_type, rank, alpha, dropout, rank_dropout,
                     lokr_decompose_factor, target_modules):
    """adapter_type별 peft config 생성 (학습/추론 공용).
    diffusers add_adapter가 내부적으로 inject_adapter_in_model을 호출하므로
    LoRA/LoHa/LoKr 모두 동일 경로로 주입된다."""
    tm = list(target_modules)
    if adapter_type == "lora":
        from peft import LoraConfig
        return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                          init_lora_weights="gaussian", target_modules=tm)
    if adapter_type == "loha":
        from peft import LoHaConfig
        return LoHaConfig(r=rank, alpha=alpha, rank_dropout=rank_dropout,
                          module_dropout=dropout, target_modules=tm)
    if adapter_type == "lokr":
        from peft import LoKrConfig
        return LoKrConfig(r=rank, alpha=alpha, rank_dropout=rank_dropout,
                          module_dropout=dropout, decompose_factor=lokr_decompose_factor,
                          target_modules=tm)
    raise ValueError(f"Unknown adapter_type: {adapter_type}")


class LoRAModel:
    """SD 1.5 컴포넌트 + LoRA 어댑터 관리"""

    def __init__(self, config: LoRAConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer: Optional[CLIPTokenizer] = None
        self.text_encoder: Optional[CLIPTextModel] = None
        self.vae: Optional[AutoencoderKL] = None
        self.unet: Optional[UNet2DConditionModel] = None
        self.noise_scheduler: Optional[DDPMScheduler] = None

        self._attn_backend = "none"

    # ── 로딩 ──────────────────────────────────────────────
    def load_components(self) -> None:
        name = self.config.pretrained_model_name_or_path
        rev = self.config.revision
        print(f"Loading SD1.5 components from {name} ...")

        self.tokenizer = CLIPTokenizer.from_pretrained(name, subfolder="tokenizer", revision=rev)
        self.text_encoder = CLIPTextModel.from_pretrained(name, subfolder="text_encoder", revision=rev)
        self.vae = AutoencoderKL.from_pretrained(name, subfolder="vae", revision=rev)
        self.unet = UNet2DConditionModel.from_pretrained(name, subfolder="unet", revision=rev)
        self.noise_scheduler = DDPMScheduler.from_pretrained(name, subfolder="scheduler", revision=rev)

        # 베이스 가중치 전부 동결 — LoRA 어댑터만 학습
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        print("Components loaded; base weights frozen.")

    # ── 어댑터 주입 (LoRA / LoHa / LoKr) ──────────────────
    def _build_adapter_config(self, target_modules):
        c = self.config
        return make_peft_config(
            c.adapter_type, c.lora_rank, c.lora_alpha, c.lora_dropout,
            c.rank_dropout, c.lokr_decompose_factor, target_modules)

    def add_adapters(self) -> None:
        print(f"Injecting adapter type = '{self.config.adapter_type}'")
        self.unet.add_adapter(self._build_adapter_config(self.config.lora_target_modules))
        self._log_trainable("UNet", self.unet)

        if self.config.train_text_encoder:
            self.text_encoder.add_adapter(
                self._build_adapter_config(self.config.lora_te_target_modules))
            self._log_trainable("TextEncoder", self.text_encoder)

    # 하위호환 별칭
    add_lora_adapters = add_adapters

    @staticmethod
    def _log_trainable(tag: str, module: torch.nn.Module) -> None:
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        total = sum(p.numel() for p in module.parameters())
        print(f"✓ LoRA on {tag}: {trainable:,}/{total:,} trainable ({100*trainable/total:.2f}%)")

    # ── 8GB 최적화 ────────────────────────────────────────
    def enable_optimizations(self) -> None:
        if self.config.gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()
            if self.config.train_text_encoder and hasattr(self.text_encoder, "gradient_checkpointing_enable"):
                self.text_encoder.gradient_checkpointing_enable()
            print("✓ gradient checkpointing")

        self._apply_attention_backend()

        if self.config.enable_vae_slicing and hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()
            print("✓ VAE slicing")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def _apply_attention_backend(self) -> None:
        """xFormers 시도 → 실패 시 PyTorch SDPA로 fallback (현재 env는 SDPA 사용)"""
        if self.config.enable_xformers:
            try:
                self.unet.enable_xformers_memory_efficient_attention()
                self._attn_backend = "xformers"
                print("✓ xFormers attention")
                return
            except Exception as e:
                print(f"  xFormers unavailable ({type(e).__name__}); falling back to SDPA")
        try:
            from diffusers.models.attention_processor import AttnProcessor2_0
            self.unet.set_attn_processor(AttnProcessor2_0())
            self._attn_backend = "sdpa"
            print("✓ PyTorch SDPA attention")
        except Exception as e:
            print(f"  SDPA unavailable: {e}")

    def cast_and_move(self, weight_dtype: torch.dtype) -> None:
        """동결 컴포넌트는 weight_dtype으로, LoRA 어댑터는 FP32 유지.
        디바이스로 이동."""
        self.vae.to(self.device, dtype=weight_dtype)
        self.unet.to(self.device)
        self.text_encoder.to(self.device)

        if weight_dtype != torch.float32:
            # UNet/TE 베이스 가중치만 캐스팅, LoRA(requires_grad) 파라미터는 FP32 유지
            self._cast_base_only(self.unet, weight_dtype)
            if not self.config.train_text_encoder:
                self.text_encoder.to(dtype=weight_dtype)
            else:
                self._cast_base_only(self.text_encoder, weight_dtype)
        print(f"✓ components cast (frozen→{weight_dtype}, LoRA→fp32) on {self.device}")

    @staticmethod
    def _cast_base_only(module: torch.nn.Module, weight_dtype: torch.dtype) -> None:
        for p in module.parameters():
            if not p.requires_grad:
                p.data = p.data.to(dtype=weight_dtype)

    # ── 학습 파라미터 ─────────────────────────────────────
    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        params = [p for p in self.unet.parameters() if p.requires_grad]
        if self.config.train_text_encoder:
            params += [p for p in self.text_encoder.parameters() if p.requires_grad]
        return params

    def set_train_mode(self) -> None:
        self.unet.train()
        self.text_encoder.train() if self.config.train_text_encoder else self.text_encoder.eval()
        self.vae.eval()

    # ── 저장 ──────────────────────────────────────────────
    def _write_meta(self, output_dir: str) -> None:
        """추론 시 어댑터 재구성을 위한 메타데이터. 모든 타입 공통."""
        import json
        c = self.config
        meta = {
            "adapter_type": c.adapter_type,
            "base_model": c.pretrained_model_name_or_path,
            "lora_rank": c.lora_rank,
            "lora_alpha": c.lora_alpha,
            "lora_dropout": c.lora_dropout,
            "rank_dropout": c.rank_dropout,
            "lokr_decompose_factor": c.lokr_decompose_factor,
            "train_text_encoder": c.train_text_encoder,
            "lora_target_modules": list(c.lora_target_modules),
            "lora_te_target_modules": list(c.lora_te_target_modules),
        }
        (Path(output_dir) / "adapter_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_adapter(self, output_dir: str, unet_module=None, text_encoder_module=None) -> str:
        """어댑터 저장 (타입별 분기).
        - lora       : diffusers 호환 pytorch_lora_weights.safetensors
                       (pipe.load_lora_weights / WebUI / ComfyUI 로드 가능)
        - loha/lokr  : PEFT 네이티브 adapter_unet.safetensors (+ TE),
                       추론 시 add_adapter + set_peft_model_state_dict 로 로드
        항상 adapter_meta.json 동봉 → infer.py가 로딩 경로 자동 판별."""
        from peft.utils import get_peft_model_state_dict

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        unet = unet_module if unet_module is not None else self.unet
        te = text_encoder_module if text_encoder_module is not None else self.text_encoder
        self._write_meta(output_dir)

        if self.config.adapter_type == "lora":
            from diffusers.utils import convert_state_dict_to_diffusers
            unet_state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
            te_state = (convert_state_dict_to_diffusers(get_peft_model_state_dict(te))
                        if self.config.train_text_encoder else None)
            StableDiffusionPipeline.save_lora_weights(
                save_directory=output_dir,
                unet_lora_layers=unet_state,
                text_encoder_lora_layers=te_state,
                safe_serialization=True,
            )
            out = str(out_path / "pytorch_lora_weights.safetensors")
        else:
            # LyCORIS: PEFT state dict를 그대로 safetensors로 저장 (CPU·contiguous)
            from safetensors.torch import save_file
            unet_sd = {k: v.detach().cpu().contiguous()
                       for k, v in get_peft_model_state_dict(unet).items()}
            save_file(unet_sd, str(out_path / "adapter_unet.safetensors"))
            if self.config.train_text_encoder:
                te_sd = {k: v.detach().cpu().contiguous()
                         for k, v in get_peft_model_state_dict(te).items()}
                save_file(te_sd, str(out_path / "adapter_text_encoder.safetensors"))
            out = str(out_path / "adapter_unet.safetensors")

        print(f"✓ {self.config.adapter_type} adapter saved → {out}")
        return out

    # 하위호환 별칭
    save_lora = save_adapter

    def clear_memory(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
