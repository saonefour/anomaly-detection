import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from anomaly_detection.artifacts import LoadedArtifact
from anomaly_detection.config import (
    ArtifactsConfig,
    Config,
    DataConfig,
    EvaluationConfig,
    ModelConfig,
    RuntimeConfig,
    WandbConfig,
)
from anomaly_detection.logging_utils import append_experiment_summary, log_evaluation_to_wandb
from anomaly_detection.padim import PaDiM, Thresholds


def _config(tmp_path: Path, mode: str = "offline") -> Config:
    return Config(
        experiment_name="leather_test_experiment",
        description="Проверка локального логгирования эксперимента.",
        seed=42,
        feature_seed=42,
        data=DataConfig(tmp_path / "data", "leather", (224, 224), 0.1),
        model=ModelConfig("resnet18", ("layer1", "layer2", "layer3"), 100, 0.01, 4.0),
        runtime=RuntimeConfig("cpu", 2, 0),
        artifacts=ArtifactsConfig(tmp_path / "artifacts" / "leather"),
        evaluation=EvaluationConfig(0.95, 0.999),
        wandb=WandbConfig("mvtec-padim", mode),
        source_path=tmp_path / "config.yaml",
        project_root=tmp_path,
    )


def _artifact(tmp_path: Path) -> LoadedArtifact:
    model = PaDiM(torch.zeros(1, 1, 2), torch.eye(2).reshape(1, 1, 2, 2))
    return LoadedArtifact(
        model=model,
        feature_indices=torch.tensor([0, 1]),
        thresholds=Thresholds(0.5, 0.4, 0.8),
        config={},
        metadata={
            "num_fit_images": 8,
            "num_val_good_images": 2,
            "fit_seconds": 1.25,
            "backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
            "torch_version": "test-torch",
            "torchvision_version": "test-torchvision",
        },
        directory=tmp_path / "artifacts" / "leather",
    )


def _metrics() -> dict:
    return {
        "image_auroc": 0.9,
        "image_auprc": 0.91,
        "pixel_auroc": 0.92,
        "aupro_0_3": 0.93,
        "latency_ms_per_image": 12.5,
        "stats_size_mib": 1.5,
        "num_test_images": 2,
        "classification": {
            "true_positives": 1,
            "true_negatives": 1,
            "false_positives": 0,
            "false_negatives": 0,
            "precision": 1.0,
            "recall": 1.0,
            "specificity": 1.0,
            "false_positive_rate": 0.0,
            "false_negative_rate": 0.0,
            "accuracy": 1.0,
            "balanced_accuracy": 1.0,
            "per_class": {
                "normal": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1},
                "anomaly": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1},
            },
        },
    }


def test_wandb_disabled_does_not_require_package(tmp_path: Path) -> None:
    result = log_evaluation_to_wandb(
        _config(tmp_path, mode="disabled"),
        _artifact(tmp_path),
        _metrics(),
        [],
        tmp_path / "outputs" / "disabled",
    )
    assert result is None


def test_offline_wandb_run_and_experiment_csv(tmp_path: Path, monkeypatch) -> None:
    output_dir = tmp_path / "outputs" / "evaluation" / "test"
    gallery_dir = output_dir / "galleries" / "false_positives"
    gallery_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(gallery_dir / "00_good_000.png")

    class FakeTable:
        def __init__(self, columns):
            self.columns = columns
            self.rows = []

        def add_data(self, *values):
            self.rows.append(values)

    class FakeRun:
        def __init__(self, name):
            self.id = "local-run-123"
            self.name = name
            self.dir = str(tmp_path / "wandb" / "offline-run-local-run-123" / "files")
            self.summary = {}
            self.payload = None
            self.finished = False

        def log(self, payload):
            self.payload = payload

        def finish(self):
            self.finished = True

    init_calls = []

    def fake_init(**kwargs):
        init_calls.append(kwargs)
        return FakeRun(kwargs["name"])

    fake_wandb = SimpleNamespace(
        init=fake_init,
        Table=FakeTable,
        Image=lambda path, caption: {"path": path, "caption": caption},
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    config = _config(tmp_path)
    artifact = _artifact(tmp_path)
    predictions = [
        {
            "path": "data/leather/test/good/000.png",
            "defect_type": "good",
            "label": 0,
            "predicted_label": 0,
            "score": 0.1,
        }
    ]
    run_info = log_evaluation_to_wandb(config, artifact, _metrics(), predictions, output_dir)
    summary_path = append_experiment_summary(config, artifact, _metrics(), output_dir, run_info)

    assert init_calls[0]["mode"] == "offline"
    assert init_calls[0]["name"] == "leather_test_experiment"
    assert init_calls[0]["notes"] == config.description
    assert init_calls[0]["dir"] == str(tmp_path)
    assert run_info["mode"] == "offline"
    assert run_info["local_dir"].endswith("offline-run-local-run-123")
    assert json.loads((output_dir / "wandb_run.json").read_text(encoding="utf-8")) == run_info
    with summary_path.open(encoding="utf-8", newline="") as file:
        record = next(csv.DictReader(file))
    assert record["experiment_name"] == "leather_test_experiment"
    assert record["feature_seed"] == "42"
    assert record["class/normal/f1"] == "1.0"
    assert record["class/anomaly/f1"] == "1.0"
    assert record["wandb_run_id"] == "local-run-123"


def test_experiment_csv_preserves_legacy_rows_when_adding_feature_seed(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs" / "evaluation" / "new"
    summary_path = output_dir.parent / "experiments.csv"
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text("experiment_name,seed\nold_experiment,42\n", encoding="utf-8")

    append_experiment_summary(
        _config(tmp_path),
        _artifact(tmp_path),
        _metrics(),
        output_dir,
        None,
    )

    with summary_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert rows[0]["experiment_name"] == "old_experiment"
    assert rows[0]["seed"] == "42"
    assert rows[0]["feature_seed"] == ""
    assert rows[1]["experiment_name"] == "leather_test_experiment"
    assert rows[1]["feature_seed"] == "42"
