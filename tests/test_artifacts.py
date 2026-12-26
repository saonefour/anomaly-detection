from pathlib import Path
from types import SimpleNamespace

import torch

from anomaly_detection.artifacts import load_artifact, save_artifact
from anomaly_detection.padim import PaDiM, Thresholds


def test_artifact_roundtrip_preserves_scores_and_metadata(tmp_path: Path) -> None:
    mean = torch.rand(2, 2, 3)
    precision = torch.eye(3).expand(2, 2, 3, 3).contiguous()
    model = PaDiM(mean, precision, gaussian_sigma=0)
    indices = torch.tensor([2, 0, 1], dtype=torch.long)
    thresholds = Thresholds(1.5, 1.0, 2.0)
    source_config = tmp_path / "source.yaml"
    source_config.write_text("experiment_name: test\n", encoding="utf-8")
    config = SimpleNamespace(
        source_path=source_config,
        model=SimpleNamespace(backbone="resnet18", layers=("layer1", "layer2", "layer3")),
        data=SimpleNamespace(image_size=(224, 224)),
    )
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    (artifact_dir / "split.json").write_text("{}\n", encoding="utf-8")
    save_artifact(
        artifact_dir,
        config,
        model,
        indices,
        thresholds,
        num_fit_images=8,
        num_val_good_images=2,
        backbone_weights="test-weights",
        fit_seconds=1.25,
    )
    assert {path.name for path in artifact_dir.iterdir()} == {
        "stats.pt",
        "config.yaml",
        "feature_indices.pt",
        "split.json",
        "metadata.json",
    }

    loaded = load_artifact(artifact_dir)
    assert torch.equal(loaded.feature_indices, indices)
    assert loaded.thresholds == thresholds
    assert loaded.metadata["num_fit_images"] == 8
    assert loaded.metadata["feature_shape"] == [2, 2]
    features = torch.rand(1, 3, 2, 2)
    original_scores, original_maps = model(features)
    loaded_scores, loaded_maps = loaded.model(features)
    torch.testing.assert_close(loaded_scores, original_scores)
    torch.testing.assert_close(loaded_maps, original_maps)
