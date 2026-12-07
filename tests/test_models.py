from __future__ import annotations

import unittest

import tensorflow as tf

from dlbenchmark.constants import MODEL_NAMES
from dlbenchmark.models import build_model


class ModelTests(unittest.TestCase):
    def test_all_models_produce_expected_output_shape(self) -> None:
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                tf.keras.backend.clear_session()
                model = build_model(name, input_shape=(32, 32, 1), num_classes=7)
                output = model(tf.zeros((1, 32, 32, 1)), training=False)
                self.assertEqual(tuple(output.shape), (1, 7))
                self.assertGreater(model.count_params(), 0)


if __name__ == "__main__":
    unittest.main()

