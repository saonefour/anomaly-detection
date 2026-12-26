"""Построение, калибровка и сохранение PaDiM-статистики."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomaly_detection.artifacts import load_artifact, save_artifact  # noqa: E402
from anomaly_detection.config import load_config  # noqa: E402
from anomaly_detection.data import build_datasets, create_dataloader  # noqa: E402
from anomaly_detection.features import (  # noqa: E402
    FrozenFeatureExtractor,
    generate_feature_indices,
    resolve_device,
    select_feature_channels,
)
from anomaly_detection.padim import PaDiM, calculate_thresholds, fit_padim  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Путь к YAML-конфигурации.")
    parser.add_argument(
        "--position-batch-size",
        type=int,
        default=64,
        help="Число пространственных позиций в батче обращения ковариаций.",
    )
    args = parser.parse_args()
    if args.position_batch_size < 1:
        parser.error("--position-batch-size должен быть положительным.")
    return args


def main() -> int:
    args = _parse_args()
    config = load_config(args.config)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = resolve_device(config.runtime.device)
    print(
        f"Эксперимент: {config.experiment_name}; device: {device}; "
        f"split seed: {config.seed}; feature seed: {config.feature_seed}"
    )

    artifact_dir = config.artifacts.dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    fit_dataset, val_dataset, _ = build_datasets(
        config.category_dir,
        artifact_dir / "split.json",
        config.seed,
        config.data.val_fraction,
        config.data.image_size,
    )
    fit_loader = create_dataloader(
        fit_dataset,
        config.runtime.batch_size,
        config.runtime.num_workers,
        shuffle=False,
        seed=config.seed,
    )
    val_loader = create_dataloader(
        val_dataset,
        config.runtime.batch_size,
        config.runtime.num_workers,
        shuffle=False,
    )
    print(f"fit: {len(fit_dataset)}, val_good: {len(val_dataset)}")

    extractor = FrozenFeatureExtractor(
        backbone=config.model.backbone,
        layers=config.model.layers,
        pretrained=True,
    ).to(device)
    print(f"Backbone: {config.model.backbone}; weights: {extractor.weights_name}")
    feature_indices = generate_feature_indices(
        extractor.total_channels,
        config.model.feature_dim,
        config.feature_seed,
    )

    started = time.perf_counter()
    statistics = fit_padim(
        extractor,
        fit_loader,
        feature_indices,
        config.model.cov_epsilon,
        device,
        position_batch_size=args.position_batch_size,
    )
    fit_seconds = time.perf_counter() - started
    model = PaDiM(
        statistics.mean,
        statistics.precision,
        config.model.gaussian_sigma,
    ).to(device)
    print(f"Статистика: mean {tuple(model.mean.shape)}, precision {tuple(model.precision.shape)}")
    print(f"Fit завершён за {fit_seconds:.2f} с")

    thresholds = calculate_thresholds(
        extractor,
        model,
        val_loader,
        feature_indices,
        device,
        config.data.image_size,
        config.evaluation.normal_score_quantile,
        config.evaluation.normal_pixel_quantile,
    )
    print(
        f"image_threshold={thresholds.image_threshold:.6f}, "
        f"pixel_threshold={thresholds.pixel_threshold:.6f}, "
        f"display_max={thresholds.display_max:.6f}"
    )
    save_artifact(
        artifact_dir,
        config,
        model,
        feature_indices,
        thresholds,
        len(fit_dataset),
        len(val_dataset),
        extractor.weights_name,
        fit_seconds,
    )

    sample = val_dataset[0]
    features = extractor(sample["image"].unsqueeze(0).to(device))
    selected = select_feature_channels(features, feature_indices)
    original_scores, original_maps = model(selected, config.data.image_size)
    loaded = load_artifact(artifact_dir)
    loaded.model.to(device)
    loaded_selected = select_feature_channels(features, loaded.feature_indices)
    loaded_scores, loaded_maps = loaded.model(loaded_selected, config.data.image_size)
    torch.testing.assert_close(loaded_scores, original_scores, rtol=0, atol=1e-6)
    torch.testing.assert_close(loaded_maps, original_maps, rtol=0, atol=1e-6)

    stats_size = (artifact_dir / "stats.pt").stat().st_size / (1024**2)
    print(f"Roundtrip: OK; stats.pt: {stats_size:.2f} MiB")
    print(f"Артефакт сохранён: {artifact_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
