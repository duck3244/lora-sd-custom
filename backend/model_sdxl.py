"""
model_sdxl.py - SDXL LoRA 모델 관리 (3단계, 실험적)

SD1.5와의 핵심 차이:
  1) 텍스트 인코더 2개 (CLIPTextModel + CLIPTextModelWithProjection) / 토크나이저 2개
  2) UNet에 added_cond_kwargs 필요: {"text_embeds": pooled, "time_ids": add_time_ids}
  3) penultimate hidden state(-2)를 두 인코더에서 뽑아 concat, pooled는 text_encoder_2에서
  4) SDXL VAE는 fp16에서 NaN → VAE만 fp32 유지(또는 fp16-fix VAE)
"""

import gc
from pathlib import Path
from typing import List, Optional

import torch
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from transformers import (
    AutoTokenizer,
    CLIPTextModel,
    CLIPTextModelWithProjection,
)

from config_sdxl import SDXLLoRAConfig
from model import make_peft_config


class SDXLLoRAModel:
    def __init__(self, config: SDXLLoRAConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.tokenizer_2 = None
        self.text_encoder = None
        self.text_encoder_2 = None
        self.vae = None
        self.unet = None
        self.noise_scheduler = None
        self.vae_dtype = torch.float32  # SDXL VAE는 fp32 권장

    # ── 로딩 ──
    def load_components(self) -> None:
        name = self.config.pretrained_model_name_or_path
        rev = self.config.revision
        print(f"Loading SDXL components from {name} ...")

        self.tokenizer = AutoTokenizer.from_pretrained(name, subfolder="tokenizer", revision=rev, use_fast=False)
        self.tokenizer_2 = AutoTokenizer.from_pretrained(name, subfolder="tokenizer_2", revision=rev, use_fast=False)
        self.text_encoder = CLIPTextModel.from_pretrained(name, subfolder="text_encoder", revision=rev)
        self.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(name, subfolder="text_encoder_2", revision=rev)

        vae_src = self.config.pretrained_vae_model_name_or_path
        if vae_src:
            self.vae = AutoencoderKL.from_pretrained(vae_src, revision=None)
        else:
            self.vae = AutoencoderKL.from_pretrained(name, subfolder="vae", revision=rev)

        self.unet = UNet2DConditionModel.from_pretrained(name, subfolder="unet", revision=rev)
        self.noise_scheduler = DDPMScheduler.from_pretrained(name, subfolder="scheduler", revision=rev)

        for m in (self.vae, self.unet, self.text_encoder, self.text_encoder_2):
            m.requires_grad_(False)
        print("SDXL components loaded; base weights frozen.")

    # ── 어댑터 주입 (UNet + 선택적 Text Encoder 2개) ──
    def _build_adapter_config(self, target_modules):
        c = self.config
        return make_peft_config(
            c.adapter_type, c.lora_rank, c.lora_alpha, c.lora_dropout,
            c.rank_dropout, c.lokr_decompose_factor, target_modules)

    def add_adapters(self) -> None:
        c = self.config
        print(f"Injecting SDXL adapter type = '{c.adapter_type}'")
        self.unet.add_adapter(self._build_adapter_config(c.lora_target_modules))
        self._log_trainable("UNet", self.unet)

        if c.train_text_encoder:
            # SDXL은 텍스트 인코더가 2개 → 둘 다 주입 (CLIP q/k/v/out_proj)
            self.text_encoder.add_adapter(self._build_adapter_config(c.lora_te_target_modules))
            self.text_encoder_2.add_adapter(self._build_adapter_config(c.lora_te_target_modules))
            self._log_trainable("TextEncoder", self.text_encoder)
            self._log_trainable("TextEncoder2", self.text_encoder_2)

    @staticmethod
    def _log_trainable(tag: str, module: torch.nn.Module) -> None:
        tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in module.parameters())
        print(f"✓ adapter on {tag}: {tr:,}/{tot:,} ({100*tr/tot:.2f}%)")

    # ── 8GB 최적화 ──
    def enable_optimizations(self) -> None:
        if self.config.gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()
            if self.config.train_text_encoder:
                for te in (self.text_encoder, self.text_encoder_2):
                    if hasattr(te, "gradient_checkpointing_enable"):
                        te.gradient_checkpointing_enable()
            print("✓ gradient checkpointing")
        if self.config.enable_xformers:
            try:
                self.unet.enable_xformers_memory_efficient_attention()
                print("✓ xFormers")
            except Exception as e:
                self._sdpa()
                print(f"  xFormers unavailable ({type(e).__name__}); using SDPA")
        else:
            self._sdpa()
        if self.config.enable_vae_slicing and hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()
            print("✓ VAE slicing")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def _sdpa(self):
        try:
            from diffusers.models.attention_processor import AttnProcessor2_0
            self.unet.set_attn_processor(AttnProcessor2_0())
        except Exception as e:
            print(f"  SDPA unavailable: {e}")

    @staticmethod
    def _cast_base_only(module: torch.nn.Module, weight_dtype: torch.dtype) -> None:
        """동결 베이스 파라미터만 캐스팅, 어댑터(requires_grad)는 fp32 유지."""
        for p in module.parameters():
            if not p.requires_grad:
                p.data = p.data.to(dtype=weight_dtype)

    def cast_and_move(self, weight_dtype: torch.dtype) -> None:
        """VAE는 fp32(NaN 방지), frozen 베이스는 weight_dtype, 어댑터는 fp32."""
        self.vae.to(self.device, dtype=self.vae_dtype)
        self.text_encoder.to(self.device)
        self.text_encoder_2.to(self.device)
        self.unet.to(self.device)
        if weight_dtype != torch.float32:
            self._cast_base_only(self.unet, weight_dtype)
            if self.config.train_text_encoder:
                # TE 어댑터는 fp32 유지 → 베이스만 캐스팅
                self._cast_base_only(self.text_encoder, weight_dtype)
                self._cast_base_only(self.text_encoder_2, weight_dtype)
            else:
                self.text_encoder.to(dtype=weight_dtype)
                self.text_encoder_2.to(dtype=weight_dtype)
        print(f"✓ SDXL cast (VAE→fp32, frozen→{weight_dtype}, adapter→fp32) on {self.device}")

    # ── 텍스트 인코딩 (SDXL 2-encoder) ──
    def encode_prompt(self, prompts: List[str], weight_dtype: torch.dtype):
        """penultimate hidden state를 두 인코더에서 뽑아 concat, pooled는 enc2에서.
        train_text_encoder=True면 grad가 흘러야 하므로 no_grad를 조건부로 적용한다."""
        embeds_list = []
        pooled = None
        pairs = [(self.tokenizer, self.text_encoder), (self.tokenizer_2, self.text_encoder_2)]
        with torch.set_grad_enabled(self.config.train_text_encoder):
            for tok, enc in pairs:
                ids = tok(prompts, padding="max_length", max_length=tok.model_max_length,
                          truncation=True, return_tensors="pt").input_ids.to(self.device)
                out = enc(ids, output_hidden_states=True)
                pooled = out[0]              # text_encoder_2(WithProjection)의 pooled를 최종 사용
                embeds_list.append(out.hidden_states[-2])  # penultimate
        prompt_embeds = torch.cat(embeds_list, dim=-1).to(dtype=weight_dtype)
        return prompt_embeds, pooled.to(dtype=weight_dtype)

    def compute_time_ids(self, bsz: int, weight_dtype: torch.dtype) -> torch.Tensor:
        r = self.config.resolution
        # (orig_h, orig_w, crop_top, crop_left, target_h, target_w)
        ids = torch.tensor([[r, r, 0, 0, r, r]], dtype=weight_dtype, device=self.device)
        return ids.repeat(bsz, 1)

    # ── 학습 파라미터 ──
    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        params = [p for p in self.unet.parameters() if p.requires_grad]
        if self.config.train_text_encoder:
            params += [p for p in self.text_encoder.parameters() if p.requires_grad]
            params += [p for p in self.text_encoder_2.parameters() if p.requires_grad]
        return params

    def set_train_mode(self):
        self.unet.train()
        if self.config.train_text_encoder:
            self.text_encoder.train()
            self.text_encoder_2.train()
        else:
            self.text_encoder.eval()
            self.text_encoder_2.eval()
        self.vae.eval()

    # ── 저장 ──
    def _write_meta(self, output_dir: str) -> None:
        """추론 시 어댑터 재구성을 위한 메타데이터 (모든 타입 공통)."""
        import json
        c = self.config
        meta = {
            "adapter_type": c.adapter_type,
            "arch": "sdxl",
            "base_model": c.pretrained_model_name_or_path,
            "lora_rank": c.lora_rank,
            "lora_alpha": c.lora_alpha,
            "lora_dropout": c.lora_dropout,
            "rank_dropout": c.rank_dropout,
            "lokr_decompose_factor": c.lokr_decompose_factor,
            "train_text_encoder": c.train_text_encoder,
            "resolution": c.resolution,
            "lora_target_modules": list(c.lora_target_modules),
            "lora_te_target_modules": list(c.lora_te_target_modules),
        }
        (Path(output_dir) / "adapter_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_adapter(self, output_dir: str, unet_module=None,
                     text_encoder_module=None, text_encoder_2_module=None) -> str:
        """어댑터 저장 (타입별 분기).
        - lora       : diffusers 호환 pytorch_lora_weights.safetensors
                       (UNet + 선택적 TE/TE2 레이어 포함, load_lora_weights/WebUI 로드)
        - loha/lokr  : PEFT 네이티브 adapter_unet.safetensors (+ TE/TE2),
                       추론 시 add_adapter + set_peft_model_state_dict 로 로드
        항상 adapter_meta.json 동봉 → infer가 로딩 경로 자동 판별."""
        from peft.utils import get_peft_model_state_dict

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        unet = unet_module if unet_module is not None else self.unet
        te = text_encoder_module if text_encoder_module is not None else self.text_encoder
        te2 = text_encoder_2_module if text_encoder_2_module is not None else self.text_encoder_2
        train_te = self.config.train_text_encoder
        self._write_meta(output_dir)

        if self.config.adapter_type == "lora":
            from diffusers.utils import convert_state_dict_to_diffusers
            unet_lora = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
            te_lora = (convert_state_dict_to_diffusers(get_peft_model_state_dict(te))
                       if train_te else None)
            te2_lora = (convert_state_dict_to_diffusers(get_peft_model_state_dict(te2))
                        if train_te else None)
            StableDiffusionXLPipeline.save_lora_weights(
                save_directory=output_dir,
                unet_lora_layers=unet_lora,
                text_encoder_lora_layers=te_lora,
                text_encoder_2_lora_layers=te2_lora,
                safe_serialization=True,
            )
            out = str(out_path / "pytorch_lora_weights.safetensors")
        else:
            # LyCORIS: PEFT state dict를 그대로 safetensors로 저장 (CPU·contiguous)
            from safetensors.torch import save_file
            unet_sd = {k: v.detach().cpu().contiguous()
                       for k, v in get_peft_model_state_dict(unet).items()}
            save_file(unet_sd, str(out_path / "adapter_unet.safetensors"))
            if train_te:
                te_sd = {k: v.detach().cpu().contiguous()
                         for k, v in get_peft_model_state_dict(te).items()}
                save_file(te_sd, str(out_path / "adapter_text_encoder.safetensors"))
                te2_sd = {k: v.detach().cpu().contiguous()
                          for k, v in get_peft_model_state_dict(te2).items()}
                save_file(te2_sd, str(out_path / "adapter_text_encoder_2.safetensors"))
            out = str(out_path / "adapter_unet.safetensors")

        print(f"✓ SDXL {self.config.adapter_type} adapter saved → {out}")
        return out

    # 하위호환 별칭 (trainer가 save_lora로 호출)
    save_lora = save_adapter

    def clear_memory(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
