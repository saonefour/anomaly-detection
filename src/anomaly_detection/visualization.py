"""Визуализация инференса без независимой нормализации отдельных heatmaps."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import functional as F

from .padim import Thresholds


def save_inference_visualization(
    original: Image.Image,
    anomaly_map: Tensor,
    score: float,
    thresholds: Thresholds,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    original = original.convert("RGB")
    anomaly_map = anomaly_map.detach().cpu().to(torch.float32)
    normalized = (anomaly_map / thresholds.display_max).clamp(0, 1)
    intensity = F.to_pil_image(normalized).resize(original.size, Image.Resampling.BILINEAR)
    zeros = Image.new("L", intensity.size, 0)
    heatmap = Image.merge("RGB", (intensity, zeros, zeros))
    highlighted = Image.blend(original, heatmap, 0.65)
    overlay = Image.composite(highlighted, original, intensity)
    predicted = (anomaly_map >= thresholds.pixel_threshold).to(torch.float32)
    predicted_mask = F.to_pil_image(predicted).resize(original.size, Image.Resampling.NEAREST)

    width, height = original.size
    panel = Image.new("RGB", (width * 3, height), "white")
    panel.paste(original, (0, 0))
    panel.paste(overlay, (width, 0))
    panel.paste(predicted_mask.convert("RGB"), (width * 2, 0))
    panel.save(output_dir / "result.png")
    predicted_mask.save(output_dir / "mask.png")
    result = {
        "anomaly_score": score,
        "prediction": "Anomaly" if score >= thresholds.image_threshold else "Normal",
        "image_threshold": thresholds.image_threshold,
        "pixel_threshold": thresholds.pixel_threshold,
        "display_max": thresholds.display_max,
        "anomalous_pixels": int((F.pil_to_tensor(predicted_mask) > 0).sum().item()),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _evaluation_panel(
    image_path: str,
    ground_truth: Tensor,
    anomaly_map: Tensor,
    score: float,
    thresholds: Thresholds,
) -> Image.Image:
    with Image.open(image_path) as source:
        original = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    ground_truth = F.to_pil_image(ground_truth.detach().cpu().to(torch.float32)).resize(
        original.size, Image.Resampling.NEAREST
    )
    normalized = (anomaly_map.detach().cpu() / thresholds.display_max).clamp(0, 1)
    intensity = F.to_pil_image(normalized).resize(original.size, Image.Resampling.BILINEAR)
    zeros = Image.new("L", intensity.size, 0)
    heatmap = Image.merge("RGB", (intensity, zeros, zeros))
    overlay = Image.composite(Image.blend(original, heatmap, 0.65), original, intensity)
    predicted = (
        F.to_pil_image((anomaly_map.detach().cpu() >= thresholds.pixel_threshold).to(torch.float32))
        .resize(original.size, Image.Resampling.NEAREST)
        .convert("RGB")
    )
    panel = Image.new("RGB", (224 * 4, 250), "white")
    for column, image in enumerate((original, ground_truth.convert("RGB"), overlay, predicted)):
        panel.paste(image, (column * 224, 0))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(panel)
    name = Path(image_path).parent.name + "/" + Path(image_path).name
    draw.text((6, 232), f"{name} | score={score:.3f} | Original GT Heatmap Mask", fill="black")
    return panel


def save_evaluation_galleries(
    scores: Tensor,
    maps: Tensor,
    labels: Tensor,
    masks: Tensor,
    paths: list[str],
    thresholds: Thresholds,
    output_dir: Path,
    max_examples: int = 8,
) -> None:
    predicted = scores >= thresholds.image_threshold
    groups = {
        "true_positives": (predicted & (labels == 1)),
        "true_negatives": (~predicted & (labels == 0)),
        "false_positives": (predicted & (labels == 0)),
        "false_negatives": (~predicted & (labels == 1)),
    }
    for group_name, selected in groups.items():
        indices = torch.where(selected)[0]
        if group_name in {"true_positives", "false_positives"}:
            order = torch.argsort(scores[indices], descending=True)
        else:
            order = torch.argsort(scores[indices])
        indices = indices[order][:max_examples]
        if not len(indices):
            continue
        group_dir = output_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        for rank, index_tensor in enumerate(indices):
            index = int(index_tensor)
            panel = _evaluation_panel(
                paths[index],
                masks[index],
                maps[index],
                float(scores[index]),
                thresholds,
            )
            source = Path(paths[index])
            panel.save(group_dir / f"{rank:02d}_{source.parent.name}_{source.stem}.png")
