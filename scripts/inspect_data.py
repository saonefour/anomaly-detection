"""Sanity check MVTec AD с отчётом, split.json и контрольным листом примеров."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomaly_detection.config import Config, load_config  # noqa: E402
from anomaly_detection.data import (  # noqa: E402
    MVTecDataset,
    MVTecSample,
    build_datasets,
    inspect_category,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Путь к YAML-конфигурации категории.")
    parser.add_argument(
        "--output-dir",
        help="Каталог отчёта. По умолчанию outputs/data_inspection/<category>.",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=4,
        help="Максимальное число дефектных примеров в контрольном листе (по умолчанию 4).",
    )
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples должен быть положительным числом.")
    return args


def _select_examples(samples: list[MVTecSample], count: int) -> list[MVTecSample]:
    normal_train = next((sample for sample in samples if sample.split == "fit"), None)
    normal_test = next(
        (sample for sample in samples if sample.split == "test" and sample.label == 0), None
    )
    defects = [sample for sample in samples if sample.label == 1]
    if len(defects) > count:
        indices = torch.linspace(0, len(defects) - 1, steps=count).to(torch.long).tolist()
        defects = [defects[index] for index in indices]
    return [sample for sample in [normal_train, normal_test, *defects] if sample is not None]


def _save_example_sheet(samples: list[MVTecSample], output_path: Path) -> None:
    panel_size = (256, 256)
    caption_height = 28
    sheet = Image.new(
        "RGB",
        (panel_size[0] * 3, (panel_size[1] + caption_height) * len(samples)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    for row, sample in enumerate(samples):
        with Image.open(sample.image_path) as source:
            original = source.convert("RGB")
            if sample.mask_path is None:
                mask = Image.new("L", original.size, 0)
            else:
                with Image.open(sample.mask_path) as source_mask:
                    mask = source_mask.convert("L")

        red = Image.new("RGB", original.size, (255, 0, 0))
        highlighted = Image.blend(original, red, 0.5)
        overlay = original.copy()
        overlay.paste(highlighted, mask=mask)

        y = row * (panel_size[1] + caption_height)
        for column, panel in enumerate((original, mask.convert("RGB"), overlay)):
            sheet.paste(
                panel.resize(panel_size, Image.Resampling.NEAREST), (column * panel_size[0], y)
            )
        caption = (
            f"{sample.split}/{sample.defect_type}/{sample.image_path.name} | "
            "Original | Ground truth | Overlay"
        )
        draw.text((6, y + panel_size[1] + 7), caption, fill="black")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def _verify_dataset_reading(
    datasets: tuple[MVTecDataset, MVTecDataset, MVTecDataset],
    image_size: tuple[int, int],
) -> dict[str, dict[str, object]]:
    checks = {}
    for name, dataset in zip(("fit", "val_good", "test"), datasets, strict=True):
        if not dataset:
            raise ValueError(f"Dataset '{name}' пуст.")
        item = dataset[0]
        expected_image_shape = (3, *image_size)
        if item["image"].shape != expected_image_shape or item["mask"].shape != image_size:
            raise ValueError(f"Dataset '{name}' возвращает неожиданные формы тензоров.")
        if not isinstance(item["image"], torch.Tensor) or not isinstance(
            item["mask"], torch.Tensor
        ):
            raise TypeError(f"Dataset '{name}' должен возвращать torch.Tensor.")
        if not torch.isfinite(item["image"]).all():
            raise ValueError(f"Dataset '{name}' возвращает NaN или Inf в изображении.")
        if not ((item["mask"] == 0) | (item["mask"] == 1)).all():
            raise ValueError(f"Dataset '{name}' возвращает небинарную маску.")
        checks[name] = {
            "length": len(dataset),
            "image_shape": list(item["image"].shape),
            "mask_shape": list(item["mask"].shape),
            "image_dtype": str(item["image"].dtype),
            "mask_dtype": str(item["mask"].dtype),
        }
    return checks


def run(config: Config, output_dir: Path, examples: int) -> Path:
    report = inspect_category(config.category_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_path = output_dir / "split.json"

    datasets = build_datasets(
        category_dir=config.category_dir,
        split_path=split_path,
        seed=config.seed,
        val_fraction=config.data.val_fraction,
        image_size=config.data.image_size,
    )
    checks = _verify_dataset_reading(datasets, config.data.image_size)
    all_samples = [*datasets[0].samples, *datasets[1].samples, *datasets[2].samples]
    _save_example_sheet(_select_examples(all_samples, examples), output_dir / "examples.png")

    payload = {
        "dataset": report.to_dict(),
        "split": {
            "path": str(split_path),
            "fit_count": len(datasets[0]),
            "val_good_count": len(datasets[1]),
            "test_count": len(datasets[2]),
        },
        "dataset_reading": checks,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Категория: {config.data.category}")
    print(f"train/good: {report.train_good_count}")
    for defect_type, count in report.test_counts.items():
        print(f"test/{defect_type}: {count}")
    print(f"fit: {len(datasets[0])}, val_good: {len(datasets[1])}, test: {len(datasets[2])}")
    print(f"Значения масок: {report.mask_values}")
    print(f"Отчёт: {report_path}")
    print(f"Примеры: {output_dir / 'examples.png'}")
    print(f"Split: {split_path}")
    report.assert_valid()
    print("Статус: OK")
    return report_path


def main() -> int:
    args = _parse_args()
    config = load_config(args.config)
    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else config.project_root / "outputs" / "data_inspection" / config.data.category
    )
    if not output_dir.is_absolute():
        output_dir = config.project_root / output_dir
    run(config, output_dir.resolve(), args.examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
