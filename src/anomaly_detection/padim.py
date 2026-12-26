"""PaDiM: нормальная статистика и Mahalanobis anomaly maps на PyTorch."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .features import FrozenFeatureExtractor, select_feature_channels


@dataclass(frozen=True)
class FitStatistics:
    mean: Tensor
    precision: Tensor
    feature_shape: tuple[int, int]
    num_images: int


@dataclass(frozen=True)
class Thresholds:
    image_threshold: float
    pixel_threshold: float
    display_max: float


class PaDiM(nn.Module):
    """Инференс по предвычисленным mean и precision matrices."""

    def __init__(self, mean: Tensor, precision: Tensor, gaussian_sigma: float = 4.0) -> None:
        super().__init__()
        if mean.ndim != 3:
            raise ValueError("mean должен иметь форму [H, W, C].")
        expected = (*mean.shape, mean.shape[-1])
        if tuple(precision.shape) != expected:
            raise ValueError(f"precision должен иметь форму {expected}.")
        if mean.dtype != torch.float32 or precision.dtype != torch.float32:
            raise ValueError("mean и precision должны храниться в float32.")
        if not torch.isfinite(mean).all() or not torch.isfinite(precision).all():
            raise ValueError("Статистика PaDiM содержит NaN или Inf.")
        self.register_buffer("mean", mean)
        self.register_buffer("precision", precision)
        self.gaussian_sigma = float(gaussian_sigma)
        self.eval()

    @property
    def feature_shape(self) -> tuple[int, int]:
        return int(self.mean.shape[0]), int(self.mean.shape[1])

    @property
    def feature_dim(self) -> int:
        return int(self.mean.shape[-1])

    @torch.inference_mode()
    def mahalanobis(self, features: Tensor) -> Tensor:
        if features.ndim != 4 or features.shape[1] != self.feature_dim:
            raise ValueError("Ожидается тензор [B, C, H, W] с C, совпадающим со статистикой.")
        if tuple(features.shape[-2:]) != self.feature_shape:
            raise ValueError("Пространственная форма признаков не совпадает со статистикой.")
        delta = features.permute(0, 2, 3, 1) - self.mean
        weighted = torch.matmul(delta.unsqueeze(-2), self.precision).squeeze(-2)
        distance_squared = (weighted * delta).sum(dim=-1)
        return torch.sqrt(distance_squared.clamp_min(0))

    @torch.inference_mode()
    def forward(
        self, features: Tensor, output_size: tuple[int, int] | None = None
    ) -> tuple[Tensor, Tensor]:
        anomaly_map = self.mahalanobis(features).unsqueeze(1)
        if output_size is not None:
            anomaly_map = F.interpolate(
                anomaly_map,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        anomaly_map = gaussian_smooth(anomaly_map, self.gaussian_sigma)
        if not torch.isfinite(anomaly_map).all():
            raise RuntimeError("Anomaly map содержит NaN или Inf.")
        scores = anomaly_map.flatten(1).max(dim=1).values
        return scores, anomaly_map.squeeze(1)


def gaussian_smooth(anomaly_map: Tensor, sigma: float) -> Tensor:
    if sigma == 0:
        return anomaly_map
    if sigma < 0:
        raise ValueError("gaussian_sigma должен быть неотрицательным.")
    radius = math.ceil(3 * sigma)
    coordinates = torch.arange(
        -radius,
        radius + 1,
        dtype=anomaly_map.dtype,
        device=anomaly_map.device,
    )
    kernel_1d = torch.exp(-(coordinates**2) / (2 * sigma**2))
    kernel_1d /= kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d).reshape(1, 1, 2 * radius + 1, 2 * radius + 1)
    return F.conv2d(anomaly_map, kernel_2d, padding=radius)


@torch.inference_mode()
def fit_padim(
    extractor: FrozenFeatureExtractor,
    dataloader: DataLoader,
    feature_indices: Tensor,
    cov_epsilon: float,
    device: torch.device,
    position_batch_size: int = 64,
) -> FitStatistics:
    """Строит mean/precision только по нормальному fit split."""

    if cov_epsilon <= 0:
        raise ValueError("cov_epsilon должен быть положительным.")
    embeddings = []
    for batch in dataloader:
        if any(split != "fit" for split in batch["split"]):
            raise ValueError("В fit Padim попал элемент не из fit split.")
        if not torch.all(batch["label"] == 0):
            raise ValueError("PaDiM fit допускает только нормальные изображения.")
        features = extractor(batch["image"].to(device))
        selected = select_feature_channels(features, feature_indices)
        embeddings.append(selected.cpu())
    if not embeddings:
        raise ValueError("Для вычисления ковариации нужны минимум два изображения.")

    combined = torch.cat(embeddings, dim=0)
    if combined.shape[0] < 2:
        raise ValueError("Для вычисления ковариации нужны минимум два изображения.")
    num_images, channels, height, width = combined.shape
    position_embeddings = combined.permute(2, 3, 0, 1).contiguous()
    flat_positions = position_embeddings.reshape(height * width, num_images, channels)
    mean = flat_positions.to(torch.float64).mean(dim=1)
    precision = torch.empty(
        (height * width, channels, channels),
        dtype=torch.float64,
    )
    identity = torch.eye(channels, dtype=torch.float64).expand(position_batch_size, -1, -1)

    for start in range(0, height * width, position_batch_size):
        batch = flat_positions[start : start + position_batch_size].to(torch.float64)
        centered = batch - batch.mean(dim=1, keepdim=True)
        covariance = centered.transpose(1, 2) @ centered / (num_images - 1)
        covariance += cov_epsilon * identity[: batch.shape[0]]
        batch_precision = torch.linalg.inv(covariance)
        if not torch.isfinite(batch_precision).all():
            raise RuntimeError(f"Неустойчивая covariance около позиции {start}.")
        precision[start : start + batch.shape[0]] = batch_precision

    result = FitStatistics(
        mean=mean.reshape(height, width, channels).to(torch.float32),
        precision=precision.reshape(height, width, channels, channels).to(torch.float32),
        feature_shape=(height, width),
        num_images=num_images,
    )
    if not torch.isfinite(result.mean).all() or not torch.isfinite(result.precision).all():
        raise RuntimeError("Статистика PaDiM содержит NaN или Inf.")
    return result


@torch.inference_mode()
def predict_dataset(
    extractor: FrozenFeatureExtractor,
    model: PaDiM,
    dataloader: DataLoader,
    feature_indices: Tensor,
    device: torch.device,
    output_size: tuple[int, int],
) -> tuple[Tensor, Tensor]:
    scores = []
    maps = []
    for batch in dataloader:
        features = extractor(batch["image"].to(device))
        selected = select_feature_channels(features, feature_indices)
        batch_scores, batch_maps = model(selected, output_size=output_size)
        scores.append(batch_scores.cpu())
        maps.append(batch_maps.cpu())
    return torch.cat(scores), torch.cat(maps)


@torch.inference_mode()
def calculate_thresholds(
    extractor: FrozenFeatureExtractor,
    model: PaDiM,
    val_loader: DataLoader,
    feature_indices: Tensor,
    device: torch.device,
    image_size: tuple[int, int],
    normal_score_quantile: float,
    normal_pixel_quantile: float,
) -> Thresholds:
    """Пороги вычисляются исключительно по val_good."""

    scores = []
    maps = []
    for batch in val_loader:
        if any(split != "val_good" for split in batch["split"]) or not torch.all(
            batch["label"] == 0
        ):
            raise ValueError("Пороги можно вычислять только по нормальному val_good split.")
        features = extractor(batch["image"].to(device))
        selected = select_feature_channels(features, feature_indices)
        batch_scores, batch_maps = model(selected, output_size=image_size)
        scores.append(batch_scores.cpu())
        maps.append(batch_maps.cpu())
    normal_scores = torch.cat(scores)
    normal_maps = torch.cat(maps)
    image_threshold = torch.quantile(normal_scores, normal_score_quantile).item()
    pixel_threshold = torch.quantile(normal_maps.flatten(), normal_pixel_quantile).item()
    display_max = max(2.0 * pixel_threshold, torch.finfo(torch.float32).eps)
    return Thresholds(float(image_threshold), float(pixel_threshold), float(display_max))
