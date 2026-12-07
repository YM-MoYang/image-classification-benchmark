from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


def configure_runtime(
    device: str = "auto",
    mixed_precision: bool = False,
    deterministic: bool = True,
    seed: int = 42,
    verbose_tensorflow: bool = False,
) -> dict[str, Any]:
    """Configure TensorFlow once, before a model is created."""
    device = device.lower()
    if device not in {"auto", "cpu", "gpu"}:
        raise ValueError("device 必须是 auto、cpu 或 gpu")

    if not verbose_tensorflow:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        selected = "CPU"
    elif device == "gpu":
        if not gpus:
            raise RuntimeError("请求使用 GPU，但 TensorFlow 未检测到 GPU")
        tf.config.set_visible_devices([gpus[0]], "GPU")
        selected = f"GPU ({gpus[0].name})"
    elif gpus:
        tf.config.set_visible_devices([gpus[0]], "GPU")
        selected = f"GPU ({gpus[0].name})"
    else:
        selected = "CPU"

    visible_gpus = tf.config.get_visible_devices("GPU")
    if visible_gpus:
        try:
            tf.config.experimental.set_memory_growth(visible_gpus[0], True)
        except (RuntimeError, ValueError):
            pass

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    if deterministic:
        try:
            tf.config.experimental.enable_op_determinism()
        except (AttributeError, RuntimeError, ValueError):
            pass

    if mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    try:
        import importlib.metadata as metadata

        directml_version = metadata.version("tensorflow-directml-plugin")
    except importlib.metadata.PackageNotFoundError:
        directml_version = None

    return {
        "selected_device": selected,
        "physical_devices": [item.name for item in tf.config.list_physical_devices()],
        "visible_gpus": [item.name for item in visible_gpus],
        "gpu_count_detected": len(gpus),
        "tensorflow_version": tf.__version__,
        "tensorflow_directml_plugin": directml_version,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "mixed_precision": tf.keras.mixed_precision.global_policy().name,
        "deterministic_requested": deterministic,
    }


def environment_summary(runtime_info: dict[str, Any]) -> str:
    return json.dumps(runtime_info, ensure_ascii=False, indent=2)


def data_readiness(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    from dlbenchmark.config import resolve_path

    keras_dir = Path.home() / ".keras" / "datasets"
    hwdb1_root = resolve_path(config["paths"]["hwdb1_root"], project_root)
    return {
        "keras_cache_dir": str(keras_dir),
        "mnist_cached": (keras_dir / "mnist.npz").exists(),
        "fashion_mnist_cached": (keras_dir / "fashion-mnist").exists(),
        "hwdb1_root": str(hwdb1_root),
        "hwdb1_train_manifest": (hwdb1_root / "train.tsv").exists(),
        "hwdb1_test_manifest": (hwdb1_root / "test.tsv").exists(),
        "hwdb1_label_map": (hwdb1_root / "labels.json").exists(),
    }

