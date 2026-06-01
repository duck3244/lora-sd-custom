"""
dataset.py - LoRA 학습용 이미지 데이터셋
캡션 지원: 이미지 `foo.jpg` 옆에 `foo.txt`가 있으면 그 내용을 프롬프트로 사용
(스타일 LoRA). 없으면 instance_prompt 사용(DreamBooth 방식).
선택적 prior-preservation(class 이미지) 지원.
"""

from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _list_images(root: str):
    return sorted(p for p in Path(root).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _build_transforms(resolution: int, center_crop: bool, random_flip: bool):
    ops = [
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution),
    ]
    if random_flip:
        ops.append(transforms.RandomHorizontalFlip())
    ops += [
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # [-1, 1]
    ]
    return transforms.Compose(ops)


class LoRADataset(Dataset):
    """인스턴스 이미지(+선택적 캡션, +선택적 class 이미지) 데이터셋"""

    def __init__(
        self,
        instance_data_root: str,
        instance_prompt: str,
        tokenizer,
        resolution: int = 512,
        center_crop: bool = True,
        random_flip: bool = False,
        use_captions: bool = True,
        class_data_root: Optional[str] = None,
        class_prompt: Optional[str] = None,
    ):
        self.tokenizer = tokenizer
        self.use_captions = use_captions
        self.instance_prompt = instance_prompt
        self.class_prompt = class_prompt

        self.instance_images = _list_images(instance_data_root)
        if not self.instance_images:
            raise ValueError(f"No images found in {instance_data_root}")

        self.class_images = _list_images(class_data_root) if class_data_root else []
        self.transform = _build_transforms(resolution, center_crop, random_flip)

        self._num_instance = len(self.instance_images)
        self._num_class = len(self.class_images)
        self._length = max(self._num_instance, self._num_class) if self.class_images else self._num_instance

        n_cap = sum(1 for p in self.instance_images if p.with_suffix(".txt").exists())
        print(f"Dataset: {self._num_instance} instance imgs "
              f"({n_cap} with captions), {self._num_class} class imgs")

    def __len__(self):
        return self._length

    def _caption_for(self, img_path: Path) -> str:
        if self.use_captions:
            txt = img_path.with_suffix(".txt")
            if txt.exists():
                content = txt.read_text(encoding="utf-8").strip()
                if content:
                    return content
        return self.instance_prompt

    def _tokenize(self, prompt: str) -> torch.Tensor:
        return self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

    def __getitem__(self, index):
        img_path = self.instance_images[index % self._num_instance]
        image = Image.open(img_path).convert("RGB")
        example = {
            "instance_images": self.transform(image),
            "instance_prompt_ids": self._tokenize(self._caption_for(img_path)),
        }
        if self.class_images:
            c_path = self.class_images[index % self._num_class]
            c_image = Image.open(c_path).convert("RGB")
            example["class_images"] = self.transform(c_image)
            example["class_prompt_ids"] = self._tokenize(self.class_prompt or "")
        return example


def collate_fn(examples, with_prior: bool):
    pixel_values = [ex["instance_images"] for ex in examples]
    input_ids = [ex["instance_prompt_ids"] for ex in examples]

    if with_prior:
        # prior 이미지를 같은 배치에 이어붙여 한 번의 forward로 처리
        pixel_values += [ex["class_images"] for ex in examples]
        input_ids += [ex["class_prompt_ids"] for ex in examples]

    pixel_values = torch.stack(pixel_values).to(memory_format=torch.contiguous_format).float()
    input_ids = torch.stack(input_ids)
    return {"pixel_values": pixel_values, "input_ids": input_ids}


def create_dataloader(dataset: LoRADataset, batch_size: int, num_workers: int, with_prior: bool):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=lambda ex: collate_fn(ex, with_prior),
        pin_memory=True,
    )
