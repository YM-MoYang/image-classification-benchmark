from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from dlbenchmark.metrics import evaluate_streaming


class PerfectModel:
    def __call__(self, images, training=False):
        targets = tf.argmax(images, axis=1)
        return tf.one_hot(targets, depth=3, dtype=tf.float32)


class MetricTests(unittest.TestCase):
    def test_perfect_predictions_produce_complete_report(self) -> None:
        labels = np.array([0, 1, 2, 0, 2], dtype=np.int32)
        one_hot = np.eye(3, dtype=np.float32)[labels]
        dataset = tf.data.Dataset.from_tensor_slices((one_hot, labels)).batch(2)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            metrics = evaluate_streaming(
                PerfectModel(),
                dataset,
                num_classes=3,
                class_names=["A", "B", "C"],
                output_dir=output,
            )
            self.assertAlmostEqual(metrics["accuracy"], 1.0)
            self.assertAlmostEqual(metrics["macro_f1"], 1.0)
            self.assertTrue((output / "per_class_metrics.csv").exists())
            self.assertTrue((output / "confusion_matrix.png").exists())
            with (output / "per_class_metrics.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main()

