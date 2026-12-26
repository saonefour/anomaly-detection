import torch

from anomaly_detection.features import (
    FrozenFeatureExtractor,
    generate_feature_indices,
    select_feature_channels,
)


def test_resnet18_feature_shapes_and_multiscale_concat() -> None:
    model = FrozenFeatureExtractor(pretrained=False)
    images = torch.rand(1, 3, 224, 224)
    maps = model.extract_layers(images)
    assert maps["layer1"].shape == (1, 64, 56, 56)
    assert maps["layer2"].shape == (1, 128, 28, 28)
    assert maps["layer3"].shape == (1, 256, 14, 14)
    combined = model(images)
    assert combined.shape == (1, 448, 56, 56)
    assert torch.isfinite(combined).all()
    assert not combined.requires_grad


def test_backbone_is_frozen_and_cannot_enter_training_mode() -> None:
    model = FrozenFeatureExtractor(pretrained=False)
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    model.train()
    assert not model.training
    assert all(not module.training for module in model.modules())


def test_feature_indices_are_deterministic_and_unique() -> None:
    first = generate_feature_indices(total_dim=448, feature_dim=100, seed=42)
    second = generate_feature_indices(total_dim=448, feature_dim=100, seed=42)
    assert torch.equal(first, second)
    assert first.dtype == torch.long
    assert len(torch.unique(first)) == 100
    features = torch.rand(2, 448, 4, 4)
    assert select_feature_channels(features, first).shape == (2, 100, 4, 4)


def test_single_layer_uses_its_native_grid() -> None:
    model = FrozenFeatureExtractor(layers=("layer2",), pretrained=False)
    features = model(torch.rand(1, 3, 224, 224))
    assert model.total_channels == 128
    assert features.shape == (1, 128, 28, 28)
