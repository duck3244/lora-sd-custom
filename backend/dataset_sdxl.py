"""
dataset_sdxl.py - SDXL용 데이터셋
SD1.5와 달리 토크나이저가 2개이므로 데이터셋은 토큰화하지 않고 원본 캡션(str)을
반환한다. 토큰화는 trainer가 두 토크나이저로 수행한다.
dataset.py의 이미지 나열/변환 헬퍼를 재사용한다.
"""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import _build_transforms, _list_images


class SDXLDataset(Dataset):
    def __init__(self, instance_data_root, instance_prompt, resolution=512,
                 center_crop=True, random_flip=False, use_captions=True):
        self.images = _list_images(instance_data_root)
        if not self.images:
            raise ValueError(f"No images in {instance_data_root}")
        self.instance_prompt = instance_prompt
        self.use_captions = use_captions
        self.transform = _build_transforms(resolution, center_crop, random_flip)
        n_cap = sum(1 for p in self.images if p.with_suffix(".txt").exists())
        print(f"SDXL dataset: {len(self.images)} imgs ({n_cap} with captions)")

    def __len__(self):
        return len(self.images)

    def _caption(self, p: Path) -> str:
        if self.use_captions:
            txt = p.with_suffix(".txt")
            if txt.exists() and txt.read_text(encoding="utf-8").strip():
                return txt.read_text(encoding="utf-8").strip()
        return self.instance_prompt

    def __getitem__(self, idx):
        p = self.images[idx]
        return {
            "pixel_values": self.transform(Image.open(p).convert("RGB")),
            "prompt": self._caption(p),
        }


def collate_fn(examples):
    pixel_values = torch.stack([e["pixel_values"] for e in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    prompts = [e["prompt"] for e in examples]
    return {"pixel_values": pixel_values, "prompts": prompts}


def create_dataloader(dataset, batch_size, num_workers):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
