from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from dlbenchmark.config import resolve_path
from dlbenchmark.data import DataBundle, load_data_bundle
from dlbenchmark.metrics import evaluate_streaming
from dlbenchmark.models import build_model


class EpochTimer(tf.keras.callbacks.Callback):
    def __init__(self) -> None:
        super().__init__()
        self.starts: list[float] = []
        self.durations: list[float] = []

    def on_epoch_begin(self, epoch, logs=None):
        self.starts.append(time.perf_counter())

    def on_epoch_end(self, epoch, logs=None):
        self.durations.append(time.perf_counter() - self.starts[-1])


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def _run_identifier(config: dict[str, Any]) -> str:
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    return (
        f"{config['dataset']}_{config['model']}_bs{config['batch_size']}"
        f"_seed{config['seed']}_{stamp}"
    )


def _bundled_data(config: dict[str, Any], project_root: Path) -> DataBundle:
    return load_data_bundle(
        dataset=config["dataset"],
        hwdb1_root=resolve_path(config["hwdb1_root"], project_root),
        input_size=config["input_size"],
        batch_size=config["batch_size"],
        validation_split=config["validation_split"],
        seed=config["seed"],
        max_train_samples=config["max_train_samples"],
        max_test_samples=config["max_test_samples"],
        cache=config["cache"],
    )


def run_experiment(
    config: dict[str, Any],
    project_root: Path,
    runtime_info: dict[str, Any],
    model_name: str,
    dataset_name: str,
) -> dict[str, Any]:
    """Train one model/dataset pair and persist a complete experiment record."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(config["seed"])
    np.random.seed(config["seed"])

    experiment_config = dict(config)
    experiment_config["model"] = model_name
    experiment_config["dataset"] = dataset_name
    run_id = _run_identifier(experiment_config)

    data = _bundled_data(experiment_config, project_root)
    model = build_model(
        model_name,
        input_shape=data.input_shape,
        num_classes=data.num_classes,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=experiment_config["learning_rate"])
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    results_dir = resolve_path(experiment_config["results_dir"], project_root)
    run_dir = results_dir / _safe_name(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_summary_path = run_dir / "model_summary.txt"
    with model_summary_path.open("w", encoding="utf-8") as handle:
        model.summary(print_fn=lambda line: handle.write(line + "\n"))

    # Warm up graph execution and the first input batch outside the timed fit call.
    first_batch, _ = next(iter(data.train_ds))
    model(first_batch, training=False)

    epoch_timer = EpochTimer()
    tensorboard_dir = resolve_path(experiment_config["tensorboard_dir"], project_root)
    validation_data = (
        data.validation_ds if data.validation_count > 0 else None
    )
    selection_metric = "val_accuracy" if validation_data is not None else "accuracy"
    best_weights_path = run_dir / "best_weights.h5"
    callbacks: list[tf.keras.callbacks.Callback] = [
        epoch_timer,
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights_path),
            monitor=selection_metric,
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tensorboard_dir / _safe_name(run_id)),
            histogram_freq=0,
            write_graph=False,
            update_freq="epoch",
        ),
    ]

    fit_started = time.perf_counter()
    history = model.fit(
        data.train_ds,
        validation_data=validation_data,
        epochs=experiment_config["epochs"],
        callbacks=callbacks,
        verbose=2,
    )
    fit_time = time.perf_counter() - fit_started
    metric_history = history.history[selection_metric]
    best_epoch = int(np.argmax(metric_history) + 1)
    best_validation_accuracy = (
        float(metric_history[best_epoch - 1])
        if selection_metric == "val_accuracy"
        else None
    )
    model.load_weights(best_weights_path)
    best_weights_path.unlink(missing_ok=True)

    metrics = evaluate_streaming(
        model,
        data.test_ds,
        data.num_classes,
        data.class_names,
        run_dir,
    )
    result: dict[str, Any] = {
        "status": "success",
        "run_id": run_id,
        "finished_at": _timestamp(),
        "config": experiment_config,
        "runtime": runtime_info,
        "dataset": {
            "name": data.name,
            "num_classes": data.num_classes,
            "input_shape": list(data.input_shape),
            "train_count": data.train_count,
            "validation_count": data.validation_count,
            "test_count": data.test_count,
            "metadata": data.metadata,
        },
        "model": {
            "name": model_name,
            "parameters": int(model.count_params()),
            "trainable_parameters": int(
                sum(np.prod(weight.shape) for weight in model.trainable_weights)
            ),
            "fp32_size_mb": float(model.count_params() * 4 / (1024**2)),
        },
        "training": {
            "fit_time_sec": fit_time,
            "epoch_time_sec": epoch_timer.durations,
            "selection_policy": "restore_best_validation_accuracy",
            "selection_metric": selection_metric,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_validation_accuracy,
            "history": {
                key: [float(value) for value in values]
                for key, values in history.history.items()
            },
        },
        "evaluation": metrics,
        "baseline_random_accuracy": 1.0 / data.num_classes,
    }
    result["relative_to_random_baseline"] = (
        metrics["accuracy"] / result["baseline_random_accuracy"]
    )

    with (run_dir / "result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    if experiment_config["save_model"]:
        models_dir = resolve_path(experiment_config["models_dir"], project_root)
        models_dir.mkdir(parents=True, exist_ok=True)
        model.save(models_dir / f"{_safe_name(run_id)}.h5", include_optimizer=False)

    return result

