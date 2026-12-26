import torch
from torch import nn
from torch.utils.data import DataLoader

from anomaly_detection.padim import PaDiM, fit_padim


def test_mahalanobis_is_zero_at_mean_and_known_elsewhere() -> None:
    mean = torch.zeros(2, 2, 3)
    precision = torch.eye(3).expand(2, 2, 3, 3).contiguous()
    model = PaDiM(mean, precision, gaussian_sigma=0)
    scores, maps = model(torch.zeros(1, 3, 2, 2))
    assert scores.item() == 0
    assert torch.count_nonzero(maps) == 0

    scores, maps = model(torch.ones(1, 3, 2, 2))
    torch.testing.assert_close(scores, torch.tensor([3**0.5]))
    torch.testing.assert_close(maps, torch.full((1, 2, 2), 3**0.5))


def test_anomaly_map_resize_smoothing_and_determinism() -> None:
    generator = torch.Generator().manual_seed(42)
    mean = torch.zeros(2, 2, 3)
    precision = torch.eye(3).expand(2, 2, 3, 3).contiguous()
    model = PaDiM(mean, precision, gaussian_sigma=1.0)
    features = torch.rand((2, 3, 2, 2), generator=generator)
    first_scores, first_maps = model(features, output_size=(8, 10))
    second_scores, second_maps = model(features, output_size=(8, 10))
    assert first_maps.shape == (2, 8, 10)
    assert torch.isfinite(first_maps).all()
    assert torch.equal(first_scores, second_scores)
    assert torch.equal(first_maps, second_maps)


class _IdentityExtractor(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images


def test_fit_is_stable_for_constant_features() -> None:
    samples = []
    for _ in range(4):
        samples.append(
            {
                "image": torch.ones(3, 2, 2),
                "label": torch.tensor(0),
                "split": "fit",
            }
        )
    loader = DataLoader(samples, batch_size=4)
    statistics = fit_padim(
        _IdentityExtractor(),
        loader,
        feature_indices=torch.arange(3),
        cov_epsilon=0.01,
        device=torch.device("cpu"),
        position_batch_size=2,
    )
    assert statistics.mean.shape == (2, 2, 3)
    assert statistics.precision.shape == (2, 2, 3, 3)
    assert statistics.feature_shape == (2, 2)
    assert statistics.num_images == 4
    assert torch.isfinite(statistics.mean).all()
    assert torch.isfinite(statistics.precision).all()
    model = PaDiM(statistics.mean, statistics.precision, gaussian_sigma=0)
    _, maps = model(torch.ones(1, 3, 2, 2))
    assert torch.isfinite(maps).all()
    assert torch.count_nonzero(maps) == 0
