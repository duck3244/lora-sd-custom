#!/usr/bin/env python3
"""
infer_sdxl.py - 학습된 SDXL 어댑터(LoRA / LoHa / LoKr)로 이미지 생성

adapter_meta.json을 읽어 로딩 경로를 자동 판별한다:
  - lora       : pipe.load_lora_weights(...)  (UNet + 선택적 TE/TE2, diffusers/WebUI 호환)
  - loha/lokr  : add_adapter + set_peft_model_state_dict  (PEFT 네이티브, TE는 2개)
                 ※ load_lora_weights는 LoHa/LoKr 미지원이므로 별도 경로

예시:
  python infer_sdxl.py --lora ../outputs/sdxl_char --prompt "a photo of sks person" --num_images 4
"""

import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline

from config_sdxl import DEFAULT_SDXL_MODEL


def slugify(text, maxlen=40):
    keep = "".join(c if c.isalnum() or c in " -_" else "" for c in text)
    return "_".join(keep.split())[:maxlen] or "image"


def attach_adapter_sdxl(pipe, lora_dir: Path, meta: dict, lora_scale: float, dtype):
    """SDXL 파이프라인에 어댑터 부착. SD1.5 infer.attach_adapter의 SDXL 2-TE 버전.
    lora→load_lora_weights, loha/lokr→PEFT 네이티브(UNet + TE/TE2)."""
    import infer  # _load_peft_adapter 재사용 (PEFT 주입+state dict 로드)

    atype = meta.get("adapter_type", "lora")
    if atype == "lora":
        pipe.load_lora_weights(str(lora_dir), weight_name="pytorch_lora_weights.safetensors")
        return {"cross_attention_kwargs": {"scale": lora_scale}}

    print(f"Loading SDXL {atype} adapter via PEFT (load_lora_weights 미지원 타입)")
    infer._load_peft_adapter(pipe.unet, lora_dir / "adapter_unet.safetensors",
                             meta, meta["lora_target_modules"])
    if meta.get("train_text_encoder"):
        te_tm = meta["lora_te_target_modules"]
        te_file = lora_dir / "adapter_text_encoder.safetensors"
        te2_file = lora_dir / "adapter_text_encoder_2.safetensors"
        if te_file.exists():
            infer._load_peft_adapter(pipe.text_encoder, te_file, meta, te_tm)
        if te2_file.exists():
            infer._load_peft_adapter(pipe.text_encoder_2, te2_file, meta, te_tm)
        pipe.text_encoder.to(dtype=dtype)
        pipe.text_encoder_2.to(dtype=dtype)
    pipe.unet.to(dtype=dtype)
    if lora_scale != 1.0:
        print(f"  NOTE: lora_scale={lora_scale}는 LoHa/LoKr 추론에 적용되지 않음 (full strength)")
    return {}


def main():
    p = argparse.ArgumentParser(description="Generate images with a trained SDXL LoRA")
    p.add_argument("--lora", type=str, required=True)
    p.add_argument("--base_model", type=str, default=None)
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--negative_prompt", type=str, default="lowres, worst quality, blurry")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--num_images", type=int, default=4)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=7.0)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="./samples_sdxl")
    args = p.parse_args()

    import infer

    lora_dir = Path(args.lora)
    meta = infer.load_meta(lora_dir)
    base_model = args.base_model or meta.get("base_model") or DEFAULT_SDXL_MODEL
    print(f"SDXL adapter_type={meta.get('adapter_type')} | base={base_model}")

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionXLPipeline.from_pretrained(base_model, torch_dtype=dtype)
    extra_kwargs = attach_adapter_sdxl(pipe, lora_dir, meta, args.lora_scale, dtype)
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    pipe.enable_vae_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.num_images):
        gen = torch.Generator(device=pipe.device).manual_seed(args.seed + i)
        image = pipe(
            prompt=args.prompt, negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
            height=args.resolution, width=args.resolution, generator=gen,
            **extra_kwargs,
        ).images[0]
        fname = out_dir / f"{i:02d}_{slugify(args.prompt)}_{args.seed + i}.png"
        image.save(fname)
        print(f"saved {fname}")


if __name__ == "__main__":
    main()
