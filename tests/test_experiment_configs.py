from collections import Counter
from pathlib import Path

import yaml

from anomaly_detection.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_experiment_plan_is_complete_and_unique() -> None:
    plan_path = PROJECT_ROOT / "configs" / "experiment_plan.yaml"
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    configs = [load_config(PROJECT_ROOT / path) for path in plan["experiments"]]

    assert len(configs) == 16
    assert Counter(config.data.category for config in configs) == {"bottle": 8, "leather": 8}
    assert len({config.experiment_name for config in configs}) == len(configs)
    assert len({config.artifacts.dir for config in configs}) == len(configs)
    assert all(config.description for config in configs)
    assert all(config.model.backbone == "resnet18" for config in configs)
    assert all(config.feature_seed == config.seed for config in configs)
    assert all(config.wandb.mode == "offline" for config in configs)


def test_stability_plan_changes_only_seed_and_output_identity() -> None:
    original_plan = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "experiment_plan.yaml").read_text(encoding="utf-8")
    )
    originals = {
        config.experiment_name: config
        for config in (load_config(PROJECT_ROOT / path) for path in original_plan["experiments"])
    }
    stability_plan = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "stability_experiment_plan.yaml").read_text(encoding="utf-8")
    )
    configs = [load_config(PROJECT_ROOT / path) for path in stability_plan["experiments"]]

    assert len(configs) == 8
    assert Counter(config.data.category for config in configs) == {"bottle": 4, "leather": 4}
    assert Counter(config.seed for config in configs) == {0: 4, 1: 4}
    assert len({config.experiment_name for config in configs}) == len(configs)
    assert len({config.artifacts.dir for config in configs}) == len(configs)
    assert {config.experiment_name for config in configs}.isdisjoint(originals)

    expected_combinations = {
        (category, seed, layers)
        for category in ("bottle", "leather")
        for seed in (0, 1)
        for layers in (("layer1", "layer2", "layer3"), ("layer1", "layer2"))
    }
    assert {
        (config.data.category, config.seed, config.model.layers) for config in configs
    } == expected_combinations

    for config in configs:
        original_name = config.experiment_name.removesuffix(f"_seed{config.seed}")
        original = originals[original_name]
        assert config.description
        assert config.data == original.data
        assert config.model == original.model
        assert config.runtime == original.runtime
        assert config.evaluation == original.evaluation
        assert config.wandb == original.wandb
        assert config.artifacts.dir != original.artifacts.dir


def test_feature_seed_plan_keeps_split_and_model_fixed() -> None:
    original_plan = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "experiment_plan.yaml").read_text(encoding="utf-8")
    )
    originals = {
        config.experiment_name: config
        for config in (load_config(PROJECT_ROOT / path) for path in original_plan["experiments"])
    }
    feature_plan = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "feature_seed_experiment_plan.yaml").read_text(encoding="utf-8")
    )
    configs = [load_config(PROJECT_ROOT / path) for path in feature_plan["experiments"]]

    assert len(configs) == 4
    assert all(config.data.category == "leather" for config in configs)
    assert all(config.seed == 42 for config in configs)
    assert Counter(config.feature_seed for config in configs) == {0: 2, 1: 2}
    assert Counter(config.model.layers for config in configs) == {
        ("layer1", "layer2", "layer3"): 2,
        ("layer1", "layer2"): 2,
    }
    assert len({config.experiment_name for config in configs}) == len(configs)
    assert len({config.artifacts.dir for config in configs}) == len(configs)
    assert {config.experiment_name for config in configs}.isdisjoint(originals)

    for config in configs:
        original_name = config.experiment_name.removesuffix(
            f"_split42_feature{config.feature_seed}"
        )
        original = originals[original_name]
        assert original.feature_seed == 42
        assert config.data == original.data
        assert config.model == original.model
        assert config.runtime == original.runtime
        assert config.evaluation == original.evaluation
        assert config.wandb == original.wandb
        assert config.artifacts.dir != original.artifacts.dir


def test_calibration_plan_changes_only_image_score_quantile() -> None:
    original_paths = {
        0: "configs/experiments/stability/padim_r18_leather_l12_seed0.yaml",
        1: "configs/experiments/stability/padim_r18_leather_l12_seed1.yaml",
        42: "configs/experiments/padim_r18_leather_l12.yaml",
    }
    originals = {seed: load_config(PROJECT_ROOT / path) for seed, path in original_paths.items()}
    calibration_plan = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "calibration_experiment_plan.yaml").read_text(encoding="utf-8")
    )
    configs = [load_config(PROJECT_ROOT / path) for path in calibration_plan["experiments"]]

    assert len(configs) == 3
    assert Counter(config.seed for config in configs) == {0: 1, 1: 1, 42: 1}
    assert len({config.experiment_name for config in configs}) == len(configs)
    assert len({config.artifacts.dir for config in configs}) == len(configs)

    for config in configs:
        original = originals[config.seed]
        original_name = original.experiment_name
        if config.seed == 42:
            original_name = f"{original_name}_seed42"
        assert config.experiment_name == f"{original_name}_q099"
        assert config.feature_seed == original.feature_seed == config.seed
        assert config.data == original.data
        assert config.model == original.model
        assert config.runtime == original.runtime
        assert config.wandb == original.wandb
        assert config.evaluation.normal_score_quantile == 0.99
        assert original.evaluation.normal_score_quantile == 0.95
        assert (
            config.evaluation.normal_pixel_quantile
            == original.evaluation.normal_pixel_quantile
            == 0.999
        )
        assert config.artifacts.dir != original.artifacts.dir


def test_validation_fraction_plan_changes_only_val_fraction() -> None:
    original_paths = {
        0: "configs/experiments/stability/padim_r18_leather_l12_seed0.yaml",
        1: "configs/experiments/stability/padim_r18_leather_l12_seed1.yaml",
        42: "configs/experiments/padim_r18_leather_l12.yaml",
    }
    originals = {seed: load_config(PROJECT_ROOT / path) for seed, path in original_paths.items()}
    validation_plan = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "validation_fraction_experiment_plan.yaml").read_text(
            encoding="utf-8"
        )
    )
    configs = [load_config(PROJECT_ROOT / path) for path in validation_plan["experiments"]]

    assert len(configs) == 3
    assert Counter(config.seed for config in configs) == {0: 1, 1: 1, 42: 1}
    assert len({config.experiment_name for config in configs}) == len(configs)
    assert len({config.artifacts.dir for config in configs}) == len(configs)

    for config in configs:
        original = originals[config.seed]
        original_name = original.experiment_name
        if config.seed == 42:
            original_name = f"{original_name}_seed42"
        assert config.experiment_name == f"{original_name}_val20"
        assert config.feature_seed == original.feature_seed == config.seed
        assert config.data.root == original.data.root
        assert config.data.category == original.data.category == "leather"
        assert config.data.image_size == original.data.image_size
        assert config.data.val_fraction == 0.2
        assert original.data.val_fraction == 0.1
        assert config.model == original.model
        assert config.runtime == original.runtime
        assert config.evaluation == original.evaluation
        assert config.wandb == original.wandb
        assert config.artifacts.dir != original.artifacts.dir
