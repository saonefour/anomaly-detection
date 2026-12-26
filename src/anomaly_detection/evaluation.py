"""Batch inference и оценка сохранённого PaDiM-артефакта."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .artifacts import LoadedArtifact
from .config import Config
from .data import MVTecDataset, create_dataloader
from .features import FrozenFeatureExtractor, select_feature_channels
from .metrics import evaluate_predictions


@dataclass
class EvaluationResult:
    metrics: dict[str, Any]
    predictions: list[dict[str, Any]]
    scores: Tensor
    maps: Tensor
    labels: Tensor
    masks: Tensor
    paths: list[str]


@torch.inference_mode()
def run_evaluation(
    config: Config,
    artifact: LoadedArtifact,
    extractor: FrozenFeatureExtractor,
    test_dataset: MVTecDataset,
    device: torch.device,
) -> EvaluationResult:
    loader = create_dataloader(
        test_dataset,
        config.runtime.batch_size,
        config.runtime.num_workers,
        shuffle=False,
    )
    # Warmup не входит в измеренный latency.
    warmup = test_dataset[0]
    warmup_features = extractor(warmup["image"].unsqueeze(0).to(device))
    warmup_selected = select_feature_channels(warmup_features, artifact.feature_indices)
    artifact.model(warmup_selected, config.data.image_size)

    scores = []
    maps = []
    labels = []
    masks = []
    paths = []
    defect_types = []
    started = time.perf_counter()
    for batch in loader:
        features = extractor(batch["image"].to(device))
        selected = select_feature_channels(features, artifact.feature_indices)
        batch_scores, batch_maps = artifact.model(selected, config.data.image_size)
        scores.append(batch_scores.cpu())
        maps.append(batch_maps.cpu())
        labels.append(batch["label"].cpu())
        masks.append(batch["mask"].cpu())
        paths.extend(batch["path"])
        defect_types.extend(batch["defect_type"])
    elapsed = time.perf_counter() - started

    all_scores = torch.cat(scores)
    all_maps = torch.cat(maps)
    all_labels = torch.cat(labels)
    all_masks = torch.cat(masks)
    metrics = evaluate_predictions(all_scores, all_maps, all_labels, all_masks, artifact.thresholds)
    metrics["latency_ms_per_image"] = elapsed / len(test_dataset) * 1000
    metrics["stats_size_mib"] = (artifact.directory / "stats.pt").stat().st_size / 1024**2
    metrics["device"] = str(device)
    metrics["num_test_images"] = len(test_dataset)

    predicted = all_scores >= artifact.thresholds.image_threshold
    predictions = []
    for index, path in enumerate(paths):
        predictions.append(
            {
                "path": path,
                "defect_type": defect_types[index],
                "label": int(all_labels[index]),
                "score": float(all_scores[index]),
                "predicted_label": int(predicted[index]),
            }
        )
    return EvaluationResult(
        metrics,
        predictions,
        all_scores,
        all_maps,
        all_labels,
        all_masks,
        paths,
    )
