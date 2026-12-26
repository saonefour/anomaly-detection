"""Локальная сводка экспериментов и необязательное логгирование в W&B."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import LoadedArtifact
from .config import Config, config_to_dict


def build_evaluation_summary(
    config: Config,
    artifact: LoadedArtifact,
    metrics: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Преобразует метрики и метаданные в плоский набор скаляров для отчётов."""

    summary: dict[str, Any] = {
        "image/auroc": metrics["image_auroc"],
        "image/auprc": metrics["image_auprc"],
        "pixel/auroc": metrics["pixel_auroc"],
        "pixel/aupro_0_3": metrics["aupro_0_3"],
        "runtime/latency_ms_per_image": metrics["latency_ms_per_image"],
        "data/category": config.data.category,
        "data/num_fit_images": artifact.metadata["num_fit_images"],
        "data/num_val_good_images": artifact.metadata["num_val_good_images"],
        "data/num_test_images": metrics["num_test_images"],
        "fit/seconds": artifact.metadata["fit_seconds"],
        "model/backbone_weights": artifact.metadata["backbone_weights"],
        "environment/torch_version": artifact.metadata["torch_version"],
        "environment/torchvision_version": artifact.metadata["torchvision_version"],
        "thresholds/image": artifact.thresholds.image_threshold,
        "thresholds/pixel": artifact.thresholds.pixel_threshold,
        "artifacts/stats_size_mib": metrics["stats_size_mib"],
        "artifacts/directory": str(artifact.directory),
        "evaluation/output_directory": str(output_dir),
    }
    classification = metrics["classification"]
    for name, value in classification.items():
        if name != "per_class":
            summary[f"classification/{name}"] = value
    for class_name, class_metrics in classification["per_class"].items():
        for metric_name, value in class_metrics.items():
            summary[f"class/{class_name}/{metric_name}"] = value
    return summary


def log_evaluation_to_wandb(
    config: Config,
    artifact: LoadedArtifact,
    metrics: dict[str, Any],
    predictions: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, str] | None:
    """Создаёт один W&B run; в offline-режиме сетевое sync не выполняется."""

    if config.wandb.mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "Для логгирования установите W&B: .venv\\Scripts\\python.exe -m pip install -e "
            "'.[wandb]'. Либо укажите wandb.mode: disabled."
        ) from exc

    run = wandb.init(
        project=config.wandb.project,
        name=config.experiment_name,
        notes=config.description,
        config=config_to_dict(config),
        mode=config.wandb.mode,
        dir=str(config.project_root),
        tags=["padim", config.data.category, config.model.backbone],
        group=config.data.category,
        job_type="fit-evaluate",
    )
    try:
        summary = build_evaluation_summary(config, artifact, metrics, output_dir)
        run.summary.update(summary)

        table = wandb.Table(
            columns=["image_path", "defect_type", "target", "prediction", "score", "correct"]
        )
        for item in predictions:
            target = "Anomaly" if item["label"] == 1 else "Normal"
            prediction = "Anomaly" if item["predicted_label"] == 1 else "Normal"
            table.add_data(
                item["path"],
                item["defect_type"],
                target,
                prediction,
                item["score"],
                target == prediction,
            )

        payload: dict[str, Any] = {"evaluation/predictions": table}
        for group_name in ("false_positives", "false_negatives"):
            images = [
                wandb.Image(str(path), caption=path.stem)
                for path in sorted((output_dir / "galleries" / group_name).glob("*.png"))
            ]
            if images:
                payload[f"gallery/{group_name}"] = images
        run.log(payload)
        local_dir = str(Path(run.dir).resolve().parent)
        run_info = {
            "id": str(run.id),
            "name": str(run.name),
            "project": config.wandb.project,
            "mode": config.wandb.mode,
            "local_dir": local_dir,
        }
    finally:
        run.finish()

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "wandb_run.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return run_info


def _append_csv_record(summary_path: Path, record: dict[str, Any]) -> None:
    """Добавляет запись, при необходимости расширяя схему старого CSV."""

    fieldnames = list(record)
    write_header = not summary_path.is_file() or summary_path.stat().st_size == 0
    if not write_header:
        with summary_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            existing_fields = reader.fieldnames
            if not existing_fields:
                raise ValueError(f"CSV не содержит заголовок: {summary_path}")
            existing_rows = list(reader)
        missing_fields = [name for name in fieldnames if name not in existing_fields]
        if missing_fields:
            fieldnames = [*existing_fields, *missing_fields]
            temporary_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
            with temporary_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(existing_rows)
            temporary_path.replace(summary_path)
        else:
            fieldnames = existing_fields

    with summary_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(record)


def append_experiment_summary(
    config: Config,
    artifact: LoadedArtifact,
    metrics: dict[str, Any],
    output_dir: Path,
    wandb_run: dict[str, str] | None,
) -> Path:
    """Добавляет скалярные результаты эксперимента в общий локальный CSV."""

    summary_path = output_dir.parent / "experiments.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "experiment_name": config.experiment_name,
        "description": config.description,
        "category": config.data.category,
        "backbone": config.model.backbone,
        "layers": "+".join(config.model.layers),
        "feature_dim": config.model.feature_dim,
        "cov_epsilon": config.model.cov_epsilon,
        "gaussian_sigma": config.model.gaussian_sigma,
        "image_size": "x".join(str(size) for size in config.data.image_size),
        "seed": config.seed,
        "feature_seed": config.feature_seed,
        "normal_score_quantile": config.evaluation.normal_score_quantile,
        "normal_pixel_quantile": config.evaluation.normal_pixel_quantile,
        **build_evaluation_summary(config, artifact, metrics, output_dir),
        "wandb_run_id": wandb_run["id"] if wandb_run else "",
        "wandb_mode": config.wandb.mode,
        "wandb_local_dir": wandb_run["local_dir"] if wandb_run else "",
    }
    _append_csv_record(summary_path, record)
    return summary_path
