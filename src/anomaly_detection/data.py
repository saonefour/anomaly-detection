"""Индексация MVTec AD, фиксированные разбиения и PyTorch Dataset."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F

from .transforms import ImageTransform, MaskTransform, empty_mask

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class MVTecSample:
    image_path: Path
    mask_path: Path | None
    label: int
    defect_type: str
    split: str


@dataclass(frozen=True)
class TrainSplit:
    fit: tuple[Path, ...]
    val_good: tuple[Path, ...]
    category: str
    seed: int
    val_fraction: float


@dataclass
class InspectionReport:
    category: str
    root: str
    train_good_count: int
    test_counts: dict[str, int]
    missing_masks: list[str]
    extra_masks: list[str]
    size_mismatches: list[str]
    unreadable_files: list[str]
    non_binary_masks: list[str]
    train_test_overlap: list[str]
    mask_values: list[int]

    @property
    def problems(self) -> dict[str, list[str]]:
        return {
            "missing_masks": self.missing_masks,
            "extra_masks": self.extra_masks,
            "size_mismatches": self.size_mismatches,
            "unreadable_files": self.unreadable_files,
            "non_binary_masks": self.non_binary_masks,
            "train_test_overlap": self.train_test_overlap,
        }

    @property
    def is_valid(self) -> bool:
        return (
            self.train_good_count > 0
            and self.test_counts.get("good", 0) > 0
            and sum(self.test_counts.values()) > self.test_counts.get("good", 0)
            and not any(self.problems.values())
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["is_valid"] = self.is_valid
        return result

    def assert_valid(self) -> None:
        if self.is_valid:
            return
        details = [f"{name}: {len(paths)}" for name, paths in self.problems.items() if paths]
        if self.train_good_count == 0:
            details.append("train/good пуст")
        if self.test_counts.get("good", 0) == 0:
            details.append("test/good пуст")
        if sum(self.test_counts.values()) == self.test_counts.get("good", 0):
            details.append("дефектные тестовые изображения отсутствуют")
        raise ValueError(f"Проверка датасета не пройдена: {', '.join(details)}")


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.as_posix(),
    )


def require_category_layout(category_dir: Path) -> None:
    required = (
        category_dir / "train" / "good",
        category_dir / "test",
        category_dir / "ground_truth",
    )
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Отсутствуют обязательные каталоги MVTec AD: " + ", ".join(missing))


def mask_path_for(image_path: Path, category_dir: Path) -> Path | None:
    relative = image_path.relative_to(category_dir / "test")
    if relative.parts[0] == "good":
        return None
    return category_dir / "ground_truth" / relative.parent / f"{image_path.stem}_mask.png"


def index_train_images(category_dir: Path, split: str = "train_good") -> list[MVTecSample]:
    require_category_layout(category_dir)
    return [
        MVTecSample(path, None, 0, "good", split)
        for path in list_images(category_dir / "train" / "good")
    ]


def index_test_images(category_dir: Path, strict: bool = True) -> list[MVTecSample]:
    require_category_layout(category_dir)
    samples = []
    missing = []
    for image_path in list_images(category_dir / "test"):
        defect_type = image_path.relative_to(category_dir / "test").parts[0]
        label = 0 if defect_type == "good" else 1
        mask_path = mask_path_for(image_path, category_dir)
        if label == 1 and not mask_path.is_file():
            missing.append(str(mask_path))
        samples.append(MVTecSample(image_path, mask_path, label, defect_type, "test"))
    if strict and missing:
        raise FileNotFoundError("Отсутствуют ground truth маски: " + ", ".join(missing))
    return samples


def _relative_image(path: Path, category_dir: Path) -> str:
    resolved = path.resolve()
    train_good = (category_dir / "train" / "good").resolve()
    if not resolved.is_relative_to(train_good):
        raise ValueError(f"В train split допускаются только изображения train/good: {path}")
    return resolved.relative_to(category_dir.resolve()).as_posix()


def create_train_split(
    train_images: Sequence[Path],
    category_dir: Path,
    seed: int,
    val_fraction: float,
) -> TrainSplit:
    """Перемешивает train/good локальным RNG и отделяет ceil(N * val_fraction)."""

    if len(train_images) < 2:
        raise ValueError("Для fit/val_good разбиения нужны минимум два изображения train/good.")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction должен находиться строго между 0 и 1.")
    records = sorted(_relative_image(path, category_dir) for path in train_images)
    if len(set(records)) != len(records):
        raise ValueError("Список train/good содержит повторяющиеся изображения.")
    random.Random(seed).shuffle(records)
    val_count = math.ceil(len(records) * val_fraction)
    val_count = min(max(val_count, 1), len(records) - 1)
    val_good = tuple(sorted((category_dir / item).resolve() for item in records[:val_count]))
    fit = tuple(sorted((category_dir / item).resolve() for item in records[val_count:]))
    return TrainSplit(fit, val_good, category_dir.name, seed, float(val_fraction))


def save_train_split(split: TrainSplit, path: Path, category_dir: Path) -> None:
    payload = {
        "version": 1,
        "category": split.category,
        "seed": split.seed,
        "val_fraction": split.val_fraction,
        "fit": [_relative_image(item, category_dir) for item in split.fit],
        "val_good": [_relative_image(item, category_dir) for item in split.val_good],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_split_paths(values: Any, name: str, category_dir: Path) -> tuple[Path, ...]:
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(item, str) for item in values)
    ):
        raise ValueError(f"Поле '{name}' в split.json должно быть непустым списком путей.")
    paths = []
    for item in values:
        relative = Path(item)
        if relative.is_absolute():
            raise ValueError(f"Путь в split.json должен быть относительным: {item}")
        path = (category_dir / relative).resolve()
        _relative_image(path, category_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Изображение из split.json не найдено: {path}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError(f"Поле '{name}' в split.json содержит дубликаты.")
    return tuple(paths)


def load_train_split(path: Path, category_dir: Path, seed: int, val_fraction: float) -> TrainSplit:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1 or payload.get("category") != category_dir.name:
        raise ValueError("split.json относится к другой версии или категории датасета.")
    if payload.get("seed") != seed or float(payload.get("val_fraction")) != float(val_fraction):
        raise ValueError("seed или val_fraction в split.json не совпадают с конфигурацией.")
    fit = _load_split_paths(payload.get("fit"), "fit", category_dir)
    val_good = _load_split_paths(payload.get("val_good"), "val_good", category_dir)
    if set(fit) & set(val_good):
        raise ValueError("fit и val_good пересекаются.")
    actual_train = {path.resolve() for path in list_images(category_dir / "train" / "good")}
    if set(fit) | set(val_good) != actual_train:
        raise ValueError("Состав train/good изменился после сохранения split.json.")
    return TrainSplit(fit, val_good, category_dir.name, seed, float(val_fraction))


def get_or_create_train_split(
    category_dir: Path,
    split_path: Path,
    seed: int,
    val_fraction: float,
) -> TrainSplit:
    if split_path.is_file():
        return load_train_split(split_path, category_dir, seed, val_fraction)
    split = create_train_split(
        list_images(category_dir / "train" / "good"), category_dir, seed, val_fraction
    )
    save_train_split(split, split_path, category_dir)
    return split


def samples_from_train_paths(paths: Sequence[Path], split: str) -> list[MVTecSample]:
    if split not in {"fit", "val_good"}:
        raise ValueError("Обучающие sample должны принадлежать fit или val_good.")
    return [MVTecSample(path, None, 0, "good", split) for path in paths]


class MVTecDataset(Dataset):
    """MVTec Dataset, возвращающий только torch.Tensor для числовых данных."""

    def __init__(
        self, samples: Sequence[MVTecSample], image_size: tuple[int, int] = (224, 224)
    ) -> None:
        self.samples = tuple(samples)
        self.image_transform = ImageTransform(image_size)
        self.mask_transform = MaskTransform(image_size)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        with Image.open(sample.image_path) as source:
            original_size = source.size
            image = self.image_transform(source)
        if sample.mask_path is None:
            mask = empty_mask(self.image_size)
        else:
            with Image.open(sample.mask_path) as source_mask:
                if source_mask.size != original_size:
                    raise ValueError(
                        f"Размер маски {sample.mask_path} не совпадает "
                        f"с изображением {sample.image_path}."
                    )
                mask = self.mask_transform(source_mask)
        return {
            "image": image,
            "mask": mask,
            "label": torch.tensor(sample.label, dtype=torch.long),
            "path": str(sample.image_path),
            "original_size": torch.tensor(original_size, dtype=torch.long),
            "split": sample.split,
            "defect_type": sample.defect_type,
        }


def build_datasets(
    category_dir: Path,
    split_path: Path,
    seed: int,
    val_fraction: float,
    image_size: tuple[int, int],
) -> tuple[MVTecDataset, MVTecDataset, MVTecDataset]:
    split = get_or_create_train_split(category_dir, split_path, seed, val_fraction)
    fit = MVTecDataset(samples_from_train_paths(split.fit, "fit"), image_size)
    val_good = MVTecDataset(samples_from_train_paths(split.val_good, "val_good"), image_size)
    test = MVTecDataset(index_test_images(category_dir, strict=True), image_size)
    return fit, val_good, test


def create_dataloader(
    dataset: MVTecDataset,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = False,
    seed: int | None = None,
) -> DataLoader:
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        generator=generator,
    )


def inspect_category(category_dir: Path) -> InspectionReport:
    """Проверяет все изображения, пары масок и независимость train/test."""

    require_category_layout(category_dir)
    train_images = list_images(category_dir / "train" / "good")
    test_images = list_images(category_dir / "test")
    actual_masks = list_images(category_dir / "ground_truth")
    test_counts = {
        path.name: len(list_images(path))
        for path in sorted((category_dir / "test").iterdir())
        if path.is_dir()
    }
    expected_masks = {
        mask_path_for(path, category_dir).resolve()
        for path in test_images
        if mask_path_for(path, category_dir) is not None
    }
    actual_mask_set = {path.resolve() for path in actual_masks}
    missing_masks = sorted(str(path) for path in expected_masks - actual_mask_set)
    extra_masks = sorted(str(path) for path in actual_mask_set - expected_masks)
    unreadable = []
    size_mismatches = []
    non_binary_masks = []
    mask_values: set[int] = set()
    image_sizes: dict[Path, tuple[int, int]] = {}

    for path in [*train_images, *test_images]:
        try:
            with Image.open(path) as image:
                image_sizes[path.resolve()] = image.size
                image.load()
        except Exception as exc:
            unreadable.append(f"{path}: {exc}")

    for mask_path in actual_masks:
        try:
            with Image.open(mask_path) as mask:
                values = torch.unique(F.pil_to_tensor(mask.convert("L")))
                mask_values.update(int(value) for value in values.tolist())
                if not set(int(value) for value in values.tolist()).issubset({0, 1, 255}):
                    non_binary_masks.append(str(mask_path))
                image_path = (
                    category_dir
                    / "test"
                    / mask_path.relative_to(category_dir / "ground_truth").parent
                    / f"{mask_path.stem.removesuffix('_mask')}{mask_path.suffix}"
                )
                image_size = image_sizes.get(image_path.resolve())
                if image_size is not None and mask.size != image_size:
                    size_mismatches.append(f"{image_path} != {mask_path}")
                mask.load()
        except Exception as exc:
            unreadable.append(f"{mask_path}: {exc}")

    train_set = {path.resolve() for path in train_images}
    test_set = {path.resolve() for path in test_images}
    overlap = sorted(str(path) for path in train_set & test_set)
    return InspectionReport(
        category=category_dir.name,
        root=str(category_dir),
        train_good_count=len(train_images),
        test_counts=test_counts,
        missing_masks=missing_masks,
        extra_masks=extra_masks,
        size_mismatches=size_mismatches,
        unreadable_files=unreadable,
        non_binary_masks=non_binary_masks,
        train_test_overlap=overlap,
        mask_values=sorted(mask_values),
    )


def iter_dataset_samples(dataset: MVTecDataset) -> Iterator[dict[str, Any]]:
    for index in range(len(dataset)):
        yield dataset[index]
