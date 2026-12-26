import pytest
import torch

from anomaly_detection.metrics import (
    aupro,
    binary_auroc,
    binary_average_precision,
    classification_metrics,
    connected_components,
)


def test_image_metrics_on_perfect_and_reversed_scores() -> None:
    target = torch.tensor([0, 0, 1, 1])
    perfect = torch.tensor([0.1, 0.2, 0.8, 0.9])
    reversed_scores = 1 - perfect
    assert binary_auroc(perfect, target) == pytest.approx(1.0)
    assert binary_average_precision(perfect, target) == pytest.approx(1.0)
    assert binary_auroc(reversed_scores, target) == pytest.approx(0.0)
    assert binary_average_precision(reversed_scores, target) == pytest.approx(5 / 12)


def test_connected_components_and_perfect_aupro() -> None:
    masks = torch.zeros(2, 6, 6)
    masks[0, 1:3, 1:3] = 1
    masks[1, 3:5, 3:5] = 1
    components = connected_components(masks[0])
    assert len(components) == 1
    assert components[0].sum() == 4
    assert aupro(masks, masks) == pytest.approx(1.0, abs=1e-6)


def test_classification_metrics_use_fixed_threshold() -> None:
    scores = torch.tensor([0.1, 0.9, 0.8, 0.2])
    target = torch.tensor([0, 0, 1, 1])
    metrics = classification_metrics(scores, target, image_threshold=0.5)
    assert metrics["true_positives"] == 1
    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["per_class"]["normal"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "support": 2,
    }
    assert metrics["per_class"]["anomaly"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "support": 2,
    }


def test_metrics_require_both_classes() -> None:
    with pytest.raises(ValueError, match="оба класса"):
        binary_auroc(torch.tensor([0.1, 0.2]), torch.tensor([0, 0]))
