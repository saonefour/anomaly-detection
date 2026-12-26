"""Оценка PaDiM на MVTec test с фиксированными val_good-порогами."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomaly_detection.artifacts import load_artifact  # noqa: E402
from anomaly_detection.config import load_config  # noqa: E402
from anomaly_detection.data import MVTecDataset, index_test_images  # noqa: E402
from anomaly_detection.evaluation import run_evaluation  # noqa: E402
from anomaly_detection.features import FrozenFeatureExtractor, resolve_device  # noqa: E402
from anomaly_detection.logging_utils import (  # noqa: E402
    append_experiment_summary,
    log_evaluation_to_wandb,
)
from anomaly_detection.visualization import save_evaluation_galleries  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Путь к YAML-конфигурации.")
    parser.add_argument("--output-dir", help="Каталог результатов оценки.")
    args = parser.parse_args()

    config = load_config(args.config)
    artifact = load_artifact(config.artifacts.dir)
    device = resolve_device(config.runtime.device)
    artifact.model.to(device)
    extractor = FrozenFeatureExtractor(
        backbone=artifact.config["model"]["backbone"],
        layers=artifact.config["model"]["layers"],
        pretrained=True,
    ).to(device)
    test_dataset = MVTecDataset(
        index_test_images(config.category_dir, strict=True),
        config.data.image_size,
    )
    result = run_evaluation(config, artifact, extractor, test_dataset, device)

    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else config.project_root / "outputs" / "evaluation" / config.experiment_name
    )
    if not output_dir.is_absolute():
        output_dir = config.project_root / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(result.metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "predictions.json").write_text(
        json.dumps(result.predictions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    save_evaluation_galleries(
        result.scores,
        result.maps,
        result.labels,
        result.masks,
        result.paths,
        artifact.thresholds,
        output_dir / "galleries",
    )
    wandb_run = log_evaluation_to_wandb(
        config,
        artifact,
        result.metrics,
        result.predictions,
        output_dir,
    )
    summary_path = append_experiment_summary(
        config,
        artifact,
        result.metrics,
        output_dir,
        wandb_run,
    )

    print(f"Image AUROC: {result.metrics['image_auroc']:.6f}")
    print(f"Image AUPRC: {result.metrics['image_auprc']:.6f}")
    print(f"Pixel AUROC: {result.metrics['pixel_auroc']:.6f}")
    print(f"AUPRO@0.3: {result.metrics['aupro_0_3']:.6f}")
    print(f"Latency: {result.metrics['latency_ms_per_image']:.2f} ms/image ({device})")
    print(f"Результаты: {output_dir}")
    print(f"Сводка экспериментов: {summary_path}")
    if wandb_run:
        print(f"W&B {wandb_run['mode']} run: {wandb_run['id']}")
        print(f"Локальные данные W&B: {wandb_run['local_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
