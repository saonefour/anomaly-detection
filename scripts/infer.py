"""Инференс одного изображения сохранённой PaDiM-моделью."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomaly_detection.artifacts import load_artifact  # noqa: E402
from anomaly_detection.config import load_config  # noqa: E402
from anomaly_detection.features import (  # noqa: E402
    FrozenFeatureExtractor,
    resolve_device,
    select_feature_channels,
)
from anomaly_detection.transforms import ImageTransform  # noqa: E402
from anomaly_detection.visualization import save_inference_visualization  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Путь к YAML-конфигурации.")
    parser.add_argument("--image", required=True, help="Путь к входному изображению.")
    parser.add_argument("--output-dir", help="Каталог результата инференса.")
    return parser.parse_args()


@torch.inference_mode()
def main() -> int:
    args = _parse_args()
    config = load_config(args.config)
    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")
    artifact = load_artifact(config.artifacts.dir)
    if artifact.config["data"]["image_size"] != list(config.data.image_size):
        raise ValueError("image_size конфига не совпадает с артефактом.")
    device = resolve_device(config.runtime.device)
    artifact.model.to(device)
    extractor = FrozenFeatureExtractor(
        backbone=artifact.config["model"]["backbone"],
        layers=artifact.config["model"]["layers"],
        pretrained=True,
    ).to(device)

    with Image.open(image_path) as source:
        original = source.convert("RGB")
        original.load()
    transform = ImageTransform(config.data.image_size)
    image = transform(original).unsqueeze(0).to(device)
    started = time.perf_counter()
    features = extractor(image)
    selected = select_feature_channels(features, artifact.feature_indices)
    # Score и smoothing должны совпадать с fit/evaluate, где threshold задан при 224×224.
    scores, maps = artifact.model(selected, output_size=config.data.image_size)
    latency_ms = (time.perf_counter() - started) * 1000
    score = scores.item()
    prediction = "Anomaly" if score >= artifact.thresholds.image_threshold else "Normal"

    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else config.project_root
        / "outputs"
        / "inference"
        / config.experiment_name
        / image_path.parent.name
        / image_path.stem
    )
    if not output_dir.is_absolute():
        output_dir = config.project_root / output_dir
    output_dir = output_dir.resolve()
    save_inference_visualization(original, maps[0], score, artifact.thresholds, output_dir)
    print(f"Prediction: {prediction}")
    print(f"Anomaly score: {score:.6f}")
    print(f"Image threshold: {artifact.thresholds.image_threshold:.6f}")
    print(f"Pixel threshold: {artifact.thresholds.pixel_threshold:.6f}")
    print(f"Latency: {latency_ms:.2f} ms ({device})")
    print(f"Результат: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
