from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np


def _classification_metrics(
    confusion: np.ndarray, class_names: list[str]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    support = confusion.sum(axis=1).astype(np.int64)
    predicted = confusion.sum(axis=0).astype(np.int64)
    true_positive = np.diag(confusion).astype(np.int64)

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    present = support > 0
    total = int(support.sum())
    weights = support / total if total else np.zeros_like(support, dtype=float)

    summary = {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "macro_precision": float(precision[present].mean()) if present.any() else 0.0,
        "macro_recall": float(recall[present].mean()) if present.any() else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "weighted_f1": float(np.dot(f1, weights)),
    }
    rows = []
    for index, name in enumerate(class_names):
        rows.append(
            {
                "label_id": index,
                "label": name,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
        )
    return summary, rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_streaming(
    model,
    dataset,
    num_classes: int,
    class_names: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    total_samples = 0
    started = time.perf_counter()

    for images, labels in dataset:
        target = labels.numpy().astype(np.int64)
        probabilities = model(images, training=False).numpy()
        predicted = probabilities.argmax(axis=1).astype(np.int64)
        selected = probabilities[np.arange(len(target)), target]
        total_loss += float(-np.log(np.clip(selected, 1e-12, 1.0)).sum())
        flat_indices = target * num_classes + predicted
        confusion += np.bincount(
            flat_indices, minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)
        total_samples += len(target)

    elapsed = time.perf_counter() - started
    if total_samples == 0:
        raise ValueError("测试集没有样本")

    summary, class_rows = _classification_metrics(confusion, class_names)
    summary["loss"] = total_loss / total_samples
    summary["sample_count"] = total_samples
    summary["evaluation_time_sec"] = elapsed
    summary["inference_ms_per_sample"] = 1000.0 * elapsed / total_samples
    summary["throughput_samples_per_sec"] = total_samples / elapsed if elapsed else 0.0

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "per_class_metrics.csv",
        class_rows,
        ["label_id", "label", "support", "precision", "recall", "f1"],
    )

    top_confusions = []
    for true_index, predicted_index in np.argwhere(confusion > 0):
        if true_index == predicted_index:
            continue
        count = int(confusion[true_index, predicted_index])
        top_confusions.append(
            {
                "true_label_id": int(true_index),
                "true_label": class_names[int(true_index)],
                "predicted_label_id": int(predicted_index),
                "predicted_label": class_names[int(predicted_index)],
                "count": count,
            }
        )
    top_confusions.sort(key=lambda row: row["count"], reverse=True)
    _write_csv(
        output_dir / "top_confusions.csv",
        top_confusions[:100],
        [
            "true_label_id",
            "true_label",
            "predicted_label_id",
            "predicted_label",
            "count",
        ],
    )

    if num_classes <= 40:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure_size = max(6, min(14, num_classes * 0.5))
        fig, ax = plt.subplots(figsize=(figure_size, figure_size))
        image = ax.imshow(confusion, interpolation="nearest", cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xlabel="Predicted label",
            ylabel="True label",
            title="Confusion Matrix",
        )
        ticks = np.arange(num_classes)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        fig.tight_layout()
        fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
        plt.close(fig)
    else:
        np.save(output_dir / "confusion_matrix.npy", confusion)

    return summary

