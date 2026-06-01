#!/usr/bin/env python3
"""
train.py - SD 1.5 LoRA 학습 CLI 엔트리

예시:
  # 스타일 LoRA (캡션 데이터셋)
  python train.py --preset style --instance_data_dir ../data/my_style --output_dir ../outputs/my_style

  # 캐릭터 LoRA (TE LoRA 포함)
  python train.py --preset character --instance_data_dir ../data/my_char \
      --instance_prompt "a photo of sks person" --output_dir ../outputs/my_char

  # 빠른 스모크 테스트
  python train.py --preset fast --instance_data_dir ../data/instance_images
"""

import argparse

from config import LoRAConfig, PRESETS, validate_config


def parse_args():
    p = argparse.ArgumentParser(description="SD1.5 LoRA training (RTX 4060 8GB)")
    p.add_argument("--preset", choices=list(PRESETS), default=None,
                   help="시작 프리셋 (style/character/object/fast)")
    p.add_argument("--pretrained_model_name_or_path", type=str, default=None)
    p.add_argument("--instance_data_dir", type=str, default=None)
    p.add_argument("--class_data_dir", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--instance_prompt", type=str, default=None)
    p.add_argument("--class_prompt", type=str, default=None)
    p.add_argument("--validation_prompt", type=str, default=None)
    p.add_argument("--use_captions", action="store_true", default=None)
    p.add_argument("--no_captions", dest="use_captions", action="store_false")
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--train_batch_size", type=int, default=None)
    p.add_argument("--gradient_accumulation_steps", type=int, default=None)
    p.add_argument("--max_train_steps", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--adapter_type", choices=["lora", "loha", "lokr"], default=None,
                   help="어댑터 종류 (LyCORIS: loha/lokr)")
    p.add_argument("--lora_rank", type=int, default=None)
    p.add_argument("--lora_alpha", type=int, default=None)
    p.add_argument("--lokr_decompose_factor", type=int, default=None)
    p.add_argument("--train_text_encoder", action="store_true", default=None)
    p.add_argument("--with_prior_preservation", action="store_true", default=None)
    p.add_argument("--snr_gamma", type=float, default=None)
    p.add_argument("--mixed_precision", choices=["fp16", "bf16", "no"], default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    config = PRESETS[args.preset]() if args.preset else LoRAConfig()

    # CLI 인자로 프리셋 덮어쓰기 (None이 아닌 값만)
    overridable = [
        "pretrained_model_name_or_path", "instance_data_dir", "class_data_dir",
        "output_dir", "instance_prompt", "class_prompt", "validation_prompt",
        "use_captions", "resolution", "train_batch_size", "gradient_accumulation_steps",
        "max_train_steps", "learning_rate", "adapter_type", "lora_rank", "lora_alpha",
        "lokr_decompose_factor", "train_text_encoder", "with_prior_preservation",
        "snr_gamma", "mixed_precision", "seed",
    ]
    for name in overridable:
        val = getattr(args, name)
        if val is not None:
            setattr(config, name, val)
    config.__post_init__()

    print("=" * 60)
    print("LoRA training config:")
    for k, v in config.to_dict().items():
        print(f"  {k} = {v}")
    print("=" * 60)

    if not validate_config(config):
        raise SystemExit("Invalid configuration. Aborting.")

    from trainer import LoRATrainer
    LoRATrainer(config).train()


if __name__ == "__main__":
    main()
