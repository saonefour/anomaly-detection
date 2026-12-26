"""Последовательный fit/evaluate набора конфигов с локальным W&B-логгированием."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anomaly_detection.config import Config, load_config  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        default="configs/experiment_plan.yaml",
        help="YAML со списком путей к конфигам экспериментов.",
    )
    parser.add_argument("--category", choices=("bottle", "leather"), help="Одна категория MVTec.")
    parser.add_argument(
        "--experiment",
        action="append",
        help="Точный experiment_name; параметр можно указать несколько раз.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Пропустить эксперименты, для которых уже есть metrics.json.",
    )
    parser.add_argument(
        "--force-fit",
        action="store_true",
        help="Повторить fit даже при наличии stats.pt (перезаписывает артефакт).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Показать план без fit/evaluate.")
    return parser.parse_args()


def _load_plan(path: Path) -> list[Config]:
    plan_path = path.expanduser().resolve()
    if not plan_path.is_file():
        raise FileNotFoundError(f"План экспериментов не найден: {plan_path}")
    payload = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("experiments"), list):
        raise ValueError("План должен содержать список 'experiments'.")
    if not payload["experiments"] or not all(
        isinstance(item, str) for item in payload["experiments"]
    ):
        raise ValueError("Список 'experiments' должен содержать непустые пути к YAML-конфигам.")

    configs = [load_config(PROJECT_ROOT / item) for item in payload["experiments"]]
    names = [config.experiment_name for config in configs]
    if len(set(names)) != len(names):
        raise ValueError("experiment_name в плане должны быть уникальными.")
    artifact_dirs = [config.artifacts.dir for config in configs]
    if len(set(artifact_dirs)) != len(artifact_dirs):
        raise ValueError("artifacts.dir в плане должны быть уникальными.")
    return configs


def _run_script(script_name: str, config_path: Path) -> None:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / script_name),
        "--config",
        str(config_path),
    ]
    print(f"Команда: {subprocess.list2cmdline(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> int:
    args = _parse_args()
    plan_path = Path(args.plan)
    if not plan_path.is_absolute():
        plan_path = PROJECT_ROOT / plan_path
    configs = _load_plan(plan_path)

    requested_names = set(args.experiment or [])
    available_names = {config.experiment_name for config in configs}
    unknown_names = requested_names - available_names
    if unknown_names:
        raise ValueError("Неизвестные experiment_name: " + ", ".join(sorted(unknown_names)))
    configs = [
        config
        for config in configs
        if (args.category is None or config.data.category == args.category)
        and (not requested_names or config.experiment_name in requested_names)
    ]
    if not configs:
        raise ValueError("По указанным фильтрам эксперименты не найдены.")

    completed = 0
    skipped = 0
    for index, config in enumerate(configs, start=1):
        output_dir = PROJECT_ROOT / "outputs" / "evaluation" / config.experiment_name
        if args.skip_existing and (output_dir / "metrics.json").is_file():
            print(
                f"[{index}/{len(configs)}] Пропущен {config.experiment_name}: "
                "metrics.json существует."
            )
            skipped += 1
            continue

        stats_path = config.artifacts.dir / "stats.pt"
        fit_needed = args.force_fit or not stats_path.is_file()
        print(f"\n[{index}/{len(configs)}] {config.experiment_name}", flush=True)
        print(f"Описание: {config.description or 'не задано'}")
        print(f"Fit: {'да' if fit_needed else 'пропущен, stats.pt уже существует'}")
        print(f"Evaluate: {output_dir}")
        if args.dry_run:
            continue
        if fit_needed:
            _run_script("fit.py", config.source_path)
        _run_script("evaluate.py", config.source_path)
        completed += 1

    if args.dry_run:
        print(f"\nDry run: запусков не выполнено; выбрано экспериментов: {len(configs) - skipped}.")
    else:
        print(f"\nГотово: выполнено {completed}, пропущено {skipped}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
