from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "runtime": {
        "device": "auto",
        "mixed_precision": False,
        "deterministic": True,
        "verbose_tensorflow": False,
    },
    "training": {
        "epochs": 10,
        "batch_size": 64,
        "learning_rate": 0.001,
        "validation_split": 0.1,
        "input_size": 64,
        "seed": 42,
        "cache": True,
        "save_model": False,
        "max_train_samples": 0,
        "max_test_samples": 0,
    },
    "paths": {
        "data_root": "DATA",
        "hwdb1_root": "DATA/HWDB1",
        "results_dir": "artifacts/results",
        "tensorboard_dir": "artifacts/tensorboard",
        "models_dir": "artifacts/models",
        "reports_dir": "reports",
    },
    "models": ["mlp", "lenet5", "alexnet", "googlenet", "resnet18"],
    "datasets": ["mnist", "fashion_mnist"],
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError("配置文件根节点必须是字典")
        config = _deep_merge(config, loaded)
    return config


def resolve_path(value: str | Path, project_root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (project_root / path).resolve()

