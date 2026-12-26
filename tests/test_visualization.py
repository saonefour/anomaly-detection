from pathlib import Path

import torch
from PIL import Image

from anomaly_detection.padim import Thresholds
from anomaly_detection.visualization import save_evaluation_galleries, save_inference_visualization


def test_inference_and_evaluation_visualizations(tmp_path: Path) -> None:
    image_path = tmp_path / "good_000.png"
    Image.new("RGB", (16, 12), "white").save(image_path)
    thresholds = Thresholds(0.5, 0.4, 0.8)
    anomaly_map = torch.zeros(12, 16)
    anomaly_map[2:5, 3:6] = 1.0
    save_inference_visualization(
        Image.new("RGB", (16, 12), "white"),
        anomaly_map,
        0.7,
        thresholds,
        tmp_path / "inference",
    )
    assert (tmp_path / "inference" / "result.png").is_file()
    assert (tmp_path / "inference" / "mask.png").is_file()

    save_evaluation_galleries(
        scores=torch.tensor([0.7]),
        maps=anomaly_map.unsqueeze(0),
        labels=torch.tensor([1]),
        masks=(anomaly_map > 0).float().unsqueeze(0),
        paths=[str(image_path)],
        thresholds=thresholds,
        output_dir=tmp_path / "galleries",
    )
    assert list((tmp_path / "galleries" / "true_positives").glob("*.png"))


def test_inference_visualization_resizes_finished_map_and_mask(tmp_path: Path) -> None:
    original = Image.new("RGB", (32, 24), "white")
    anomaly_map = torch.zeros(12, 16)
    anomaly_map[2:5, 3:6] = 1.0
    thresholds = Thresholds(0.5, 0.4, 0.8)
    save_inference_visualization(
        original,
        anomaly_map,
        0.7,
        thresholds,
        tmp_path / "resized",
    )
    with Image.open(tmp_path / "resized" / "result.png") as panel:
        assert panel.size == (96, 24)
    with Image.open(tmp_path / "resized" / "mask.png") as mask:
        assert mask.size == (32, 24)
        assert set(mask.tobytes()).issubset({0, 255})
