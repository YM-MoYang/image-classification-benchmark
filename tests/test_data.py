from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import tensorflow as tf
from PIL import Image

from dlbenchmark.data import _binary_image_loader, read_manifest


class ManifestTests(unittest.TestCase):
    def test_relative_paths_are_resolved_from_manifest_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "images" / "sample.png"
            image.parent.mkdir()
            image.touch()
            manifest = root / "train.tsv"
            manifest.write_text("images/sample.png\t7\n", encoding="utf-8")

            paths, labels = read_manifest(manifest)
            self.assertEqual(paths, [str(image.resolve())])
            self.assertEqual(labels, [7])

    def test_invalid_manifest_reports_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "bad.tsv"
            manifest.write_text("image.png 3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "第 1 行"):
                read_manifest(manifest)

    def test_hwdb1_white_background_can_be_inverted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "white.png"
            Image.new("L", (8, 8), color=255).save(path)
            image, label = _binary_image_loader(
                tf.constant(str(path)),
                tf.constant(3),
                input_size=8,
                invert=True,
            )
            self.assertEqual(int(label), 3)
            self.assertAlmostEqual(float(tf.reduce_max(image)), 0.0)


if __name__ == "__main__":
    unittest.main()

