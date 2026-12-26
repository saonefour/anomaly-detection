"""Загрузка и валидация YAML-конфигураций экспериментов."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Ошибка в содержимом конфигурационного файла."""


@dataclass(frozen=True)
class DataConfig:
    root: Path
    category: str
    image_size: tuple[int, int]
    val_fraction: float


@dataclass(frozen=True)
class ModelConfig:
    backbone: str
    layers: tuple[str, ...]
    feature_dim: int
    cov_epsilon: float
    gaussian_sigma: float


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    batch_size: int
    num_workers: int


@dataclass(frozen=True)
class ArtifactsConfig:
    dir: Path


@dataclass(frozen=True)
class EvaluationConfig:
    normal_score_quantile: float
    normal_pixel_quantile: float


@dataclass(frozen=True)
class WandbConfig:
    project: str
    mode: str


@dataclass(frozen=True)
class Config:
    experiment_name: str
    description: str
    seed: int
    feature_seed: int
    data: DataConfig
    model: ModelConfig
    runtime: RuntimeConfig
    artifacts: ArtifactsConfig
    evaluation: EvaluationConfig
    wandb: WandbConfig
    source_path: Path
    project_root: Path

    @property
    def category_dir(self) -> Path:
        return self.data.root / self.data.category


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"Раздел '{name}' должен быть YAML-объектом.")
    return value


def _required(mapping: dict[str, Any], key: str, section: str = "") -> Any:
    if key not in mapping:
        prefix = f"{section}." if section else ""
        raise ConfigError(f"В конфигурации отсутствует параметр '{prefix}{key}'.")
    return mapping[key]


def _find_project_root(config_path: Path) -> Path:
    for parent in config_path.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src").is_dir():
            return parent
    raise ConfigError(
        f"Не удалось найти корень проекта для {config_path}. "
        "Ожидаются pyproject.toml и каталог src."
    )


def _resolve_path(value: Any, project_root: Path, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError(f"Параметр '{name}' должен содержать непустой путь.")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _parse_image_size(value: Any) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in value)
    ):
        raise ConfigError("data.image_size должен быть списком двух положительных целых чисел.")
    return int(value[0]), int(value[1])


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"Параметр '{name}' должен быть положительным целым числом.")
    return value


def _fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) < 1:
        raise ConfigError(f"Параметр '{name}' должен находиться строго между 0 и 1.")
    return float(value)


def load_config(path: str | Path, project_root: str | Path | None = None) -> Config:
    """Читает конфиг и разрешает пути относительно корня проекта."""

    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Конфигурационный файл не найден: {source_path}")
    root = (
        Path(project_root).expanduser().resolve()
        if project_root
        else _find_project_root(source_path)
    )

    with source_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    raw = _mapping(raw, "root")

    data = _mapping(_required(raw, "data"), "data")
    model = _mapping(_required(raw, "model"), "model")
    runtime = _mapping(_required(raw, "runtime"), "runtime")
    artifacts = _mapping(_required(raw, "artifacts"), "artifacts")
    evaluation = _mapping(_required(raw, "evaluation"), "evaluation")
    wandb = _mapping(_required(raw, "wandb"), "wandb")

    experiment_name = str(_required(raw, "experiment_name")).strip()
    if not experiment_name:
        raise ConfigError("experiment_name не должен быть пустым.")
    seed = _required(raw, "seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigError("seed должен быть неотрицательным целым числом.")
    feature_seed = raw.get("feature_seed", seed)
    if isinstance(feature_seed, bool) or not isinstance(feature_seed, int) or feature_seed < 0:
        raise ConfigError("feature_seed должен быть неотрицательным целым числом.")

    category = str(_required(data, "category", "data")).strip()
    if not category:
        raise ConfigError("data.category не должен быть пустым.")

    layers_value = _required(model, "layers", "model")
    if (
        not isinstance(layers_value, list)
        or not layers_value
        or not all(isinstance(layer, str) and layer.strip() for layer in layers_value)
    ):
        raise ConfigError("model.layers должен быть непустым списком названий слоёв.")
    if len(set(layers_value)) != len(layers_value):
        raise ConfigError("model.layers не должен содержать повторяющиеся слои.")

    cov_epsilon = _required(model, "cov_epsilon", "model")
    if (
        isinstance(cov_epsilon, bool)
        or not isinstance(cov_epsilon, (int, float))
        or cov_epsilon <= 0
    ):
        raise ConfigError("model.cov_epsilon должен быть положительным числом.")
    gaussian_sigma = _required(model, "gaussian_sigma", "model")
    if (
        isinstance(gaussian_sigma, bool)
        or not isinstance(gaussian_sigma, (int, float))
        or gaussian_sigma < 0
    ):
        raise ConfigError("model.gaussian_sigma должен быть неотрицательным числом.")

    device = str(_required(runtime, "device", "runtime")).lower()
    if device not in {"cpu", "cuda", "auto"}:
        raise ConfigError("runtime.device должен быть одним из: cpu, cuda, auto.")
    num_workers = _required(runtime, "num_workers", "runtime")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ConfigError("runtime.num_workers должен быть неотрицательным целым числом.")

    wandb_mode = str(_required(wandb, "mode", "wandb")).lower()
    if wandb_mode not in {"offline", "online", "disabled"}:
        raise ConfigError("wandb.mode должен быть одним из: offline, online, disabled.")

    return Config(
        experiment_name=experiment_name,
        description=str(raw.get("description", "")).strip(),
        seed=seed,
        feature_seed=feature_seed,
        data=DataConfig(
            root=_resolve_path(_required(data, "root", "data"), root, "data.root"),
            category=category,
            image_size=_parse_image_size(_required(data, "image_size", "data")),
            val_fraction=_fraction(_required(data, "val_fraction", "data"), "data.val_fraction"),
        ),
        model=ModelConfig(
            backbone=str(_required(model, "backbone", "model")).strip(),
            layers=tuple(layers_value),
            feature_dim=_positive_int(
                _required(model, "feature_dim", "model"), "model.feature_dim"
            ),
            cov_epsilon=float(cov_epsilon),
            gaussian_sigma=float(gaussian_sigma),
        ),
        runtime=RuntimeConfig(
            device=device,
            batch_size=_positive_int(
                _required(runtime, "batch_size", "runtime"), "runtime.batch_size"
            ),
            num_workers=num_workers,
        ),
        artifacts=ArtifactsConfig(
            dir=_resolve_path(_required(artifacts, "dir", "artifacts"), root, "artifacts.dir")
        ),
        evaluation=EvaluationConfig(
            normal_score_quantile=_fraction(
                _required(evaluation, "normal_score_quantile", "evaluation"),
                "evaluation.normal_score_quantile",
            ),
            normal_pixel_quantile=_fraction(
                _required(evaluation, "normal_pixel_quantile", "evaluation"),
                "evaluation.normal_pixel_quantile",
            ),
        ),
        wandb=WandbConfig(
            project=str(_required(wandb, "project", "wandb")).strip(),
            mode=wandb_mode,
        ),
        source_path=source_path,
        project_root=root,
    )


def config_to_dict(config: Config) -> dict[str, Any]:
    """Преобразует конфиг в JSON-совместимый словарь для отчётов."""

    result = asdict(config)
    for key in ("source_path", "project_root"):
        result[key] = str(result[key])
    result["data"]["root"] = str(result["data"]["root"])
    result["artifacts"]["dir"] = str(result["artifacts"]["dir"])
    return result
