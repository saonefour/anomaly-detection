"""Frozen torchvision backbone и multiscale-признаки PaDiM."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision import models

SUPPORTED_LAYERS = ("layer1", "layer2", "layer3")
BACKBONE_CHANNELS = {
    "resnet18": {"layer1": 64, "layer2": 128, "layer3": 256},
    "wide_resnet50_2": {"layer1": 256, "layer2": 512, "layer3": 1024},
}


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("В конфиге указан CUDA, но torch.cuda.is_available() вернул False.")
    return torch.device(requested)


class FrozenFeatureExtractor(nn.Module):
    """ResNet, который всегда остаётся в eval mode и не строит граф градиентов."""

    def __init__(
        self,
        backbone: str = "resnet18",
        layers: Sequence[str] = SUPPORTED_LAYERS,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone not in BACKBONE_CHANNELS:
            raise ValueError(f"Неподдерживаемый backbone: {backbone}")
        if not layers or any(layer not in SUPPORTED_LAYERS for layer in layers):
            raise ValueError(f"layers должны быть подмножеством {SUPPORTED_LAYERS}")
        if len(set(layers)) != len(layers):
            raise ValueError("Список layers содержит дубликаты.")

        self.backbone_name = backbone
        self.layers = tuple(layer for layer in SUPPORTED_LAYERS if layer in layers)
        if pretrained:
            if backbone == "resnet18":
                weights = models.ResNet18_Weights.DEFAULT
                model = models.resnet18(weights=weights)
            else:
                weights = models.Wide_ResNet50_2_Weights.DEFAULT
                model = models.wide_resnet50_2(weights=weights)
            self.weights_name = str(weights)
        else:
            model = (
                models.resnet18(weights=None)
                if backbone == "resnet18"
                else models.wide_resnet50_2(weights=None)
            )
            self.weights_name = "random-initialization"
        self.backbone = model
        self.backbone.requires_grad_(False)
        self.train(False)

    @property
    def total_channels(self) -> int:
        return sum(BACKBONE_CHANNELS[self.backbone_name][layer] for layer in self.layers)

    def train(self, mode: bool = True) -> FrozenFeatureExtractor:
        # Backbone содержит BatchNorm: training mode недопустим даже случайно.
        super().train(False)
        return self

    @torch.inference_mode()
    def extract_layers(self, images: Tensor) -> dict[str, Tensor]:
        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        outputs = {}
        for name in SUPPORTED_LAYERS:
            x = getattr(self.backbone, name)(x)
            outputs[name] = x
        return {name: outputs[name] for name in self.layers}

    @torch.inference_mode()
    def forward(self, images: Tensor) -> Tensor:
        feature_maps = self.extract_layers(images)
        target_size = feature_maps[self.layers[0]].shape[-2:]
        resized = [
            features
            if features.shape[-2:] == target_size
            else F.interpolate(features, size=target_size, mode="bilinear", align_corners=False)
            for features in feature_maps.values()
        ]
        return torch.cat(resized, dim=1)


def generate_feature_indices(total_dim: int, feature_dim: int, seed: int) -> Tensor:
    """Создаёт воспроизводимый набор уникальных индексов каналов на CPU."""

    if not 0 < feature_dim <= total_dim:
        raise ValueError(f"feature_dim должен быть от 1 до {total_dim}.")
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(total_dim, generator=generator)[:feature_dim].to(torch.long)


def select_feature_channels(features: Tensor, indices: Tensor) -> Tensor:
    if features.ndim != 4:
        raise ValueError("Ожидается тензор признаков [B, C, H, W].")
    return features.index_select(1, indices.to(features.device))
