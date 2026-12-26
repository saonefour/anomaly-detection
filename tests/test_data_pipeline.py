from pathlib import Path

import torch
from PIL import Image

from anomaly_detection.data import (
    build_datasets,
    create_dataloader,
    create_train_split,
    index_test_images,
    inspect_category,
    list_images,
    load_train_split,
    save_train_split,
)
from anomaly_detection.transforms import IMAGENET_MEAN, IMAGENET_STD, ImageTransform, MaskTransform


def _make_category(root: Path, train_count: int = 10) -> Path:
    category = root / "toy"
    (category / "train" / "good").mkdir(parents=True)
    (category / "test" / "good").mkdir(parents=True)
    (category / "test" / "crack").mkdir(parents=True)
    (category / "ground_truth" / "crack").mkdir(parents=True)
    for index in range(train_count):
        Image.new("RGB", (16, 12), (index, 10, 20)).save(
            category / "train" / "good" / f"{index:03d}.png"
        )
    Image.new("RGB", (16, 12), "white").save(category / "test" / "good" / "000.png")
    Image.new("RGB", (16, 12), "white").save(category / "test" / "crack" / "000.png")
    mask = Image.new("L", (16, 12), 0)
    mask.paste(255, (0, 0, 8, 6))
    mask.save(category / "ground_truth" / "crack" / "000_mask.png")
    return category


def test_image_and_mask_transforms() -> None:
    image = Image.new("RGB", (8, 6), (255, 255, 255))
    transformed = ImageTransform((4, 4))(image)
    assert transformed.shape == (3, 4, 4)
    assert transformed.dtype == torch.float32
    mean = torch.tensor(IMAGENET_MEAN).reshape(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).reshape(3, 1, 1)
    expected = (1.0 - mean) / std
    torch.testing.assert_close(transformed, expected.expand_as(transformed), rtol=1e-5, atol=1e-6)

    mask = Image.new("L", (4, 4), 0)
    mask.putpixel((0, 0), 255)
    transformed_mask = MaskTransform((4, 4))(mask)
    assert transformed_mask.shape == (4, 4)
    assert transformed_mask.dtype == torch.float32
    assert set(torch.unique(transformed_mask).tolist()).issubset({0.0, 1.0})
    assert transformed_mask.sum() == 1


def test_split_is_deterministic_and_roundtrips(tmp_path: Path) -> None:
    category = _make_category(tmp_path)
    train_images = list_images(category / "train" / "good")
    first = create_train_split(train_images, category, seed=42, val_fraction=0.2)
    second = create_train_split(train_images, category, seed=42, val_fraction=0.2)
    assert first.fit == second.fit
    assert first.val_good == second.val_good
    assert len(first.fit) == 8
    assert len(first.val_good) == 2
    assert not set(first.fit) & set(first.val_good)
    split_path = tmp_path / "split.json"
    save_train_split(first, split_path, category)
    loaded = load_train_split(split_path, category, seed=42, val_fraction=0.2)
    assert loaded == first


def test_datasets_return_torch_tensors_and_dataloader_batches(tmp_path: Path) -> None:
    category = _make_category(tmp_path)
    fit, val_good, test = build_datasets(
        category,
        tmp_path / "split.json",
        seed=42,
        val_fraction=0.2,
        image_size=(8, 8),
    )
    assert len(fit) == 8
    assert len(val_good) == 2
    assert len(test) == 2
    assert all(sample.label == 0 for sample in [*fit.samples, *val_good.samples])

    normal = next(test[index] for index in range(len(test)) if test.samples[index].label == 0)
    defect = next(test[index] for index in range(len(test)) if test.samples[index].label == 1)
    assert normal["image"].shape == (3, 8, 8)
    assert normal["mask"].shape == (8, 8)
    assert normal["label"] == 0
    assert normal["mask"].sum() == 0
    assert defect["label"] == 1
    assert defect["mask"].sum() > 0
    assert torch.isfinite(defect["image"]).all()

    batch = next(iter(create_dataloader(fit, batch_size=2, shuffle=True, seed=42)))
    assert batch["image"].shape == (2, 3, 8, 8)
    assert batch["mask"].shape == (2, 8, 8)
    assert batch["label"].dtype == torch.int64


def test_inspection_accepts_valid_category(tmp_path: Path) -> None:
    category = _make_category(tmp_path)
    report = inspect_category(category)
    report.assert_valid()
    assert report.train_good_count == 10
    assert report.test_counts == {"crack": 1, "good": 1}
    assert report.mask_values == [0, 255]
    defect = next(sample for sample in index_test_images(category) if sample.label == 1)
    assert defect.mask_path.is_file()
