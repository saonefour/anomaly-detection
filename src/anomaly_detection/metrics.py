"""Threshold-free и threshold-based метрики на torch.Tensor."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .padim import Thresholds


def _binary_inputs(scores: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    scores = scores.detach().cpu().flatten().to(torch.float32)
    target = target.detach().cpu().flatten().to(torch.long)
    if scores.shape != target.shape or scores.numel() == 0:
        raise ValueError("scores и target должны быть непустыми и иметь одинаковый размер.")
    if not torch.all((target == 0) | (target == 1)):
        raise ValueError("target должен быть бинарным.")
    if not torch.any(target == 1) or not torch.any(target == 0):
        raise ValueError("Для метрики нужны оба класса.")
    return scores, target


def _binary_curve(scores: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    scores, target = _binary_inputs(scores, target)
    sorted_scores, indices = torch.sort(scores, descending=True)
    sorted_target = target[indices]
    distinct = torch.where(sorted_scores[1:] != sorted_scores[:-1])[0]
    threshold_indices = torch.cat([distinct, torch.tensor([sorted_scores.numel() - 1])])
    true_positives = torch.cumsum(sorted_target, dim=0)[threshold_indices]
    false_positives = (1 + threshold_indices) - true_positives
    return true_positives, false_positives, sorted_scores[threshold_indices]


def binary_auroc(scores: Tensor, target: Tensor) -> float:
    true_positives, false_positives, _ = _binary_curve(scores, target)
    _, target = _binary_inputs(scores, target)
    total_positive = target.sum()
    total_negative = target.numel() - total_positive
    tpr = torch.cat([torch.zeros(1), true_positives / total_positive])
    fpr = torch.cat([torch.zeros(1), false_positives / total_negative])
    return float(torch.trapezoid(tpr, fpr).item())


def binary_average_precision(scores: Tensor, target: Tensor) -> float:
    true_positives, false_positives, _ = _binary_curve(scores, target)
    _, target = _binary_inputs(scores, target)
    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / target.sum()
    recall_increase = recall - torch.cat([torch.zeros(1), recall[:-1]])
    return float((precision * recall_increase).sum().item())


def connected_components(mask: Tensor) -> list[Tensor]:
    """8-connected components через повторное max_pool2d-расширение frontier."""

    mask = mask.detach().cpu().bool()
    if mask.ndim != 2:
        raise ValueError("connected_components ожидает маску [H, W].")
    remaining = mask.clone()
    components = []
    while remaining.any():
        seed = remaining.nonzero(as_tuple=False)[0]
        frontier = torch.zeros_like(mask)
        frontier[seed[0], seed[1]] = True
        component = torch.zeros_like(mask)
        while frontier.any():
            component |= frontier
            expanded = F.max_pool2d(
                frontier.to(torch.float32)[None, None],
                kernel_size=3,
                stride=1,
                padding=1,
            )[0, 0].bool()
            frontier = expanded & mask & ~component
        components.append(component)
        remaining &= ~component
    return components


def _region_labels(masks: Tensor) -> tuple[Tensor, Tensor]:
    labels = torch.zeros(masks.shape, dtype=torch.long)
    region_count = 0
    for image_index, mask in enumerate(masks):
        for component in connected_components(mask):
            region_count += 1
            labels[image_index][component] = region_count
    if region_count == 0:
        raise ValueError("AUPRO требует хотя бы один дефектный регион.")
    region_sizes = torch.bincount(labels.flatten(), minlength=region_count + 1)[1:].to(
        torch.float32
    )
    return labels, region_sizes


def aupro(
    anomaly_maps: Tensor,
    masks: Tensor,
    max_fpr: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """AUPRO до max_fpr с 8-connected регионами и torch.trapezoid."""

    maps = anomaly_maps.detach().cpu().to(torch.float32)
    masks = masks.detach().cpu().to(torch.float32)
    if maps.shape != masks.shape or maps.ndim != 3:
        raise ValueError("anomaly_maps и masks должны иметь форму [N, H, W].")
    if not 0 < max_fpr <= 1 or num_thresholds < 2:
        raise ValueError("Некорректные max_fpr или num_thresholds.")
    labels, region_sizes = _region_labels(masks)
    unique_scores = torch.unique(maps, sorted=True)
    if unique_scores.numel() > num_thresholds:
        indices = torch.linspace(0, unique_scores.numel() - 1, steps=num_thresholds).long().unique()
        thresholds = unique_scores[indices]
    else:
        thresholds = unique_scores
    normal_count = int((masks == 0).sum().item())
    if normal_count == 0:
        raise ValueError("AUPRO требует нормальные пиксели.")

    fpr_values = [0.0]
    pro_values = [0.0]
    region_count = region_sizes.numel()
    for threshold in thresholds.flip(0):
        predicted = maps >= threshold
        false_positive = int((predicted & (masks == 0)).sum().item())
        fpr = false_positive / normal_count
        region_intersections = torch.bincount(
            labels[predicted & (labels > 0)],
            minlength=region_count + 1,
        )[1:].to(torch.float32)
        pro = float(((region_intersections / region_sizes).mean()).item())
        fpr_values.append(fpr)
        pro_values.append(pro)

    fpr_tensor = torch.tensor(fpr_values)
    pro_tensor = torch.tensor(pro_values)
    keep = fpr_tensor <= max_fpr
    x = fpr_tensor[keep]
    y = pro_tensor[keep]
    next_index = len(x)
    if x[-1] < max_fpr and next_index < len(fpr_tensor):
        x0, x1 = fpr_tensor[next_index - 1], fpr_tensor[next_index]
        y0, y1 = pro_tensor[next_index - 1], pro_tensor[next_index]
        weight = (max_fpr - x0) / (x1 - x0)
        x = torch.cat([x, torch.tensor([max_fpr])])
        y = torch.cat([y, (y0 + weight * (y1 - y0)).reshape(1)])
    return float((torch.trapezoid(y, x) / max_fpr).item())


def classification_metrics(
    scores: Tensor, target: Tensor, image_threshold: float
) -> dict[str, Any]:
    scores, target = _binary_inputs(scores, target)
    predicted = scores >= image_threshold
    tp = int(((predicted == 1) & (target == 1)).sum())
    tn = int(((predicted == 0) & (target == 0)).sum())
    fp = int(((predicted == 1) & (target == 0)).sum())
    fn = int(((predicted == 0) & (target == 1)).sum())

    anomaly_precision = tp / (tp + fp) if tp + fp else 0.0
    anomaly_recall = tp / (tp + fn) if tp + fn else 0.0
    normal_precision = tn / (tn + fn) if tn + fn else 0.0
    normal_recall = tn / (tn + fp) if tn + fp else 0.0
    anomaly_f1 = (
        2 * anomaly_precision * anomaly_recall / (anomaly_precision + anomaly_recall)
        if anomaly_precision + anomaly_recall
        else 0.0
    )
    normal_f1 = (
        2 * normal_precision * normal_recall / (normal_precision + normal_recall)
        if normal_precision + normal_recall
        else 0.0
    )
    return {
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": anomaly_precision,
        "recall": anomaly_recall,
        "specificity": normal_recall,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "balanced_accuracy": (anomaly_recall + normal_recall) / 2,
        "per_class": {
            "normal": {
                "precision": normal_precision,
                "recall": normal_recall,
                "f1": normal_f1,
                "support": tn + fp,
            },
            "anomaly": {
                "precision": anomaly_precision,
                "recall": anomaly_recall,
                "f1": anomaly_f1,
                "support": tp + fn,
            },
        },
    }


def evaluate_predictions(
    scores: Tensor,
    anomaly_maps: Tensor,
    labels: Tensor,
    masks: Tensor,
    thresholds: Thresholds,
) -> dict[str, Any]:
    return {
        "image_auroc": binary_auroc(scores, labels),
        "image_auprc": binary_average_precision(scores, labels),
        "pixel_auroc": binary_auroc(anomaly_maps.flatten(), masks.flatten()),
        "aupro_0_3": aupro(anomaly_maps, masks, max_fpr=0.3),
        "classification": classification_metrics(scores, labels, thresholds.image_threshold),
    }
