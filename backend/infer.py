#!/usr/bin/env python3
"""
infer.py - 학습된 어댑터(LoRA / LoHa / LoKr)로 이미지 생성

어댑터 디렉토리의 adapter_meta.json을 읽어 로딩 경로를 자동 판별한다:
  - lora       : pipe.load_lora_weights(...)  (diffusers/WebUI 호환)
  - loha/lokr  : add_adapter + set_peft_model_state_dict  (PEFT 네이티브)
                 ※ load_lora_weights는 LoHa/LoKr를 지원하지 않으므로 별도 경로

예시:
  python infer.py --lora ../outputs/my_style --prompt "a cat in sks style" --num_images 4
"""

import argparse
import json
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

from config import DEFAULT_BASE_MODEL
from model import make_peft_config


def slugify(text: str, maxlen: int = 40) -> str:
    keep = "".join(c if c.isalnum() or c in " -_" else "" for c in text)
    return "_".join(keep.split())[:maxlen] or "image"


def load_meta(lora_dir: Path) -> dict:
    meta_path = lora_dir / "adapter_meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    # 메타 없으면 표준 LoRA로 간주 (1단계 호환)
    return {"adapter_type": "lora", "train_text_encoder": False}


def _load_peft_adapter(module, st_path: Path, meta: dict, target_modules):
    """LoHa/LoKr 어댑터를 module(unet 또는 text_encoder)에 주입 후 가중치 로드."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = make_peft_config(
        adapter_type=meta["adapter_type"],
        rank=meta["lora_rank"], alpha=meta["lora_alpha"],
        dropout=meta.get("lora_dropout", 0.0),
        rank_dropout=meta.get("rank_dropout", 0.0),
        lokr_decompose_factor=meta.get("lokr_decompose_factor", -1),
        target_modules=target_modules,
    )
    module.add_adapter(cfg)
    state = load_file(str(st_path))
    res = set_peft_model_state_dict(module, state)
    unexpected = len(getattr(res, "unexpected_keys", []) or [])
    if unexpected:
        print(f"  WARN: {unexpected} unexpected keys while loading {st_path.name}")


def attach_adapter(pipe, lora_dir: Path, meta: dict, lora_scale: float, dtype):
    atype = meta.get("adapter_type", "lora")
    if atype == "lora":
        pipe.load_lora_weights(str(lora_dir), weight_name="pytorch_lora_weights.safetensors")
        return {"cross_attention_kwargs": {"scale": lora_scale}}

    # LyCORIS: PEFT 네이티브 경로
    print(f"Loading {atype} adapter via PEFT (load_lora_weights 미지원 타입)")
    _load_peft_adapter(pipe.unet, lora_dir / "adapter_unet.safetensors",
                       meta, meta["lora_target_modules"])
    te_file = lora_dir / "adapter_text_encoder.safetensors"
    if meta.get("train_text_encoder") and te_file.exists():
        _load_peft_adapter(pipe.text_encoder, te_file, meta, meta["lora_te_target_modules"])
    # 주입된 fp32 어댑터를 파이프라인 dtype에 맞춤
    pipe.unet.to(dtype=dtype)
    pipe.text_encoder.to(dtype=dtype)
    if lora_scale != 1.0:
        print(f"  NOTE: lora_scale={lora_scale}는 LoHa/LoKr 추론에 적용되지 않음 (full strength)")
    return {}  # cross_attention scale 미적용


def main():
    p = argparse.ArgumentParser(description="Generate images with a trained adapter (LoRA/LoHa/LoKr)")
    p.add_argument("--lora", type=str, required=True, help="어댑터 디렉토리 (adapter_meta.json 포함)")
    p.add_argument("--base_model", type=str, default=None, help="미지정 시 meta의 base_model 사용")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--negative_prompt", type=str,
                   default="lowres, bad anatomy, worst quality, blurry")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--num_images", type=int, default=4)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="./samples")
    args = p.parse_args()

    lora_dir = Path(args.lora)
    meta = load_meta(lora_dir)
    base_model = args.base_model or meta.get("base_model") or DEFAULT_BASE_MODEL
    print(f"adapter_type={meta.get('adapter_type')} | base={base_model}")

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model, torch_dtype=dtype,
        safety_checker=None, requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    extra_kwargs = attach_adapter(pipe, lora_dir, meta, args.lora_scale, dtype)

    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass  # SDPA fallback (자동)
    pipe.enable_vae_slicing()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.num_images):
        gen = torch.Generator(device=pipe.device).manual_seed(args.seed + i)
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            height=args.resolution, width=args.resolution,
            generator=gen,
            **extra_kwargs,
        ).images[0]
        fname = out_dir / f"{i:02d}_{slugify(args.prompt)}_{args.seed + i}.png"
        image.save(fname)
        print(f"saved {fname}")


if __name__ == "__main__":
    main()
