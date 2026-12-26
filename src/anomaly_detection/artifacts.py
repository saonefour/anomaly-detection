"""Сохранение и загрузка самодостаточных PaDiM-артефактов."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torchvision
import yaml
from torch import Tensor

from .config import Config
from .padim import PaDiM, Thresholds

ARTIFACT_VERSION = 1


@dataclass
class LoadedArtifact:
    model: PaDiM
    feature_indices: Tensor
    thresholds: Thresholds
    config: dict[str, Any]
    metadata: dict[str, Any]
    directory: Path


def _torch_save(value: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _torch_load(path: Path) -> Any:
    return torch.load(path, map_location="cpu", weights_only=True)


def save_artifact(
    directory: Path,
    config: Config,
    model: PaDiM,
    feature_indices: Tensor,
    thresholds: Thresholds,
    num_fit_images: int,
    num_val_good_images: int,
    backbone_weights: str,
    fit_seconds: float,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if feature_indices.dtype != torch.long or feature_indices.ndim != 1:
        raise ValueError("feature_indices должен быть одномерным LongTensor.")
    if feature_indices.numel() != model.feature_dim:
        raise ValueError("Число feature_indices не совпадает с размерностью статистики.")

    stats = {
        "artifact_version": ARTIFACT_VERSION,
        "mean": model.mean.detach().cpu(),
        "precision": model.precision.detach().cpu(),
        "gaussian_sigma": model.gaussian_sigma,
        "image_threshold": thresholds.image_threshold,
        "pixel_threshold": thresholds.pixel_threshold,
        "display_max": thresholds.display_max,
        "backbone": config.model.backbone,
        "layers": list(config.model.layers),
        "image_size": list(config.data.image_size),
    }
    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "framework_version": ARTIFACT_VERSION,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "backbone_weights": backbone_weights,
        "num_fit_images": num_fit_images,
        "num_val_good_images": num_val_good_images,
        "feature_shape": list(model.feature_shape),
        "feature_dim": model.feature_dim,
        "fit_seconds": fit_seconds,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _torch_save(stats, directory / "stats.pt")
    _torch_save(feature_indices.detach().cpu(), directory / "feature_indices.pt")
    shutil.copyfile(config.source_path, directory / "config.yaml")
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not (directory / "split.json").is_file():
        raise FileNotFoundError("split.json должен быть создан в каталоге артефакта до сохранения.")


def load_artifact(directory: Path) -> LoadedArtifact:
    stats = _torch_load(directory / "stats.pt")
    if stats.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError("Неподдерживаемая версия PaDiM-артефакта.")
    feature_indices = _torch_load(directory / "feature_indices.pt")
    thresholds = Thresholds(
        float(stats["image_threshold"]),
        float(stats["pixel_threshold"]),
        float(stats["display_max"]),
    )
    model = PaDiM(stats["mean"], stats["precision"], float(stats["gaussian_sigma"]))
    if feature_indices.numel() != model.feature_dim:
        raise ValueError("feature_indices не совпадают со stats.pt.")
    with (directory / "config.yaml").open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return LoadedArtifact(model, feature_indices, thresholds, config, metadata, directory)
