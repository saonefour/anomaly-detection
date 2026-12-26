"""Детерминированная предобработка PIL-изображений в torch.Tensor."""

from __future__ import annotations

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import InterpolationMode, v2
from torchvision.transforms import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageTransform:
    """RGB -> resize -> float32 CHW -> ImageNet normalization.

    image_size задаётся как (height, width). Простое растягивание может менять
    пропорции объекта; это осознанное ограничение MVP.
    """

    def __init__(self, image_size: tuple[int, int] = (224, 224)) -> None:
        self.image_size = image_size
        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(image_size, interpolation=InterpolationMode.BILINEAR, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __call__(self, image: Image.Image) -> Tensor:
        return self.transform(image.convert("RGB"))


class MaskTransform:
    """Nearest-neighbor resize и бинаризация ground truth в float32."""

    def __init__(self, image_size: tuple[int, int] = (224, 224)) -> None:
        self.image_size = image_size

    def __call__(self, mask: Image.Image) -> Tensor:
        tensor = F.pil_to_tensor(mask.convert("L"))
        tensor = F.resize(
            tensor,
            list(self.image_size),
            interpolation=InterpolationMode.NEAREST,
            antialias=False,
        )
        return (tensor.squeeze(0) > 0).to(torch.float32)


def empty_mask(image_size: tuple[int, int]) -> Tensor:
    """Возвращает нулевую маску для нормального изображения."""

    return torch.zeros(image_size, dtype=torch.float32)
