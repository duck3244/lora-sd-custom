#!/usr/bin/env python3
"""
train_sdxl.py - SDXL LoRA 학습 CLI (3단계, 실험적)

⚠️ 8GB 경고: 실제 SDXL(stabilityai/stable-diffusion-xl-base-1.0)은 ~13GB 다운로드 +
8GB VRAM에서 512px·rank8로도 OOM 가능. 8GB 확실 경로는 SD1.5(train.py).

예시 (실제 SDXL):
  python train_sdxl.py --instance_data_dir ../data/my_char --output_dir ../outputs/sdxl_char

예시 (코드 검증용 초경량 테스트 모델 — 구조만 SDXL):
  python train_sdxl.py --pretrained_model_name_or_path hf-internal-testing/tiny-stable-diffusion-xl-pipe \
      --instance_data_dir ../data/instance_images --max_train_steps 2 --preset fast
"""

import argparse

from config_sdxl import SDXLLoRAConfig, sdxl_preset, validate_sdxl


def parse_args():
    p = argparse.ArgumentParser(description="SDXL LoRA training (experimental, 8GB tight)")
    p.add_argument("--preset", choices=["default", "fast"], default="default")
    p.add_argument("--pretrained_model_name_or_path", type=str, default=None)
    p.add_argument("--pretrained_vae_model_name_or_path", type=str, default=None)
    p.add_argument("--instance_data_dir", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--instance_prompt", type=str, default=None)
    p.add_argument("--validation_prompt", type=str, default=None)
    p.add_argument("--use_captions", action="store_true", default=None)
    p.add_argument("--no_captions", dest="use_captions", action="store_false")
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--gradient_accumulation_steps", type=int, default=None)
    p.add_argument("--max_train_steps", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--adapter_type", choices=["lora", "loha", "lokr"], default=None)
    p.add_argument("--lora_rank", type=int, default=None)
    p.add_argument("--lora_alpha", type=int, default=None)
    p.add_argument("--lokr_decompose_factor", type=int, default=None)
    p.add_argument("--train_text_encoder", action="store_true", default=None,
                   help="텍스트 인코더 2개에 어댑터 주입 (⚠️ 8GB OOM 위험↑)")
    p.add_argument("--text_encoder_lr", type=float, default=None)
    p.add_argument("--mixed_precision", choices=["fp16", "bf16", "no"], default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    config = sdxl_preset(args.preset)
    overridable = [
        "pretrained_model_name_or_path", "pretrained_vae_model_name_or_path",
        "instance_data_dir", "output_dir", "instance_prompt", "validation_prompt",
        "use_captions", "resolution", "gradient_accumulation_steps", "max_train_steps",
        "learning_rate", "adapter_type", "lora_rank", "lora_alpha",
        "lokr_decompose_factor", "train_text_encoder", "text_encoder_lr",
        "mixed_precision", "seed",
    ]
    for name in overridable:
        val = getattr(args, name)
        if val is not None:
            setattr(config, name, val)
    config.__post_init__()

    print("=" * 60)
    print("SDXL LoRA config:")
    for k, v in config.to_dict().items():
        print(f"  {k} = {v}")
    print("=" * 60)

    if not validate_sdxl(config):
        raise SystemExit("Invalid configuration.")

    from trainer_sdxl import SDXLLoRATrainer
    SDXLLoRATrainer(config).train()


if __name__ == "__main__":
    main()
