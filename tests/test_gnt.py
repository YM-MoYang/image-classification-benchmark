from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dlbenchmark.gnt import convert_hwdb1


def _write_gnt(path: Path, labels: list[str]) -> None:
    with path.open("wb") as handle:
        for index, label in enumerate(labels):
            pixels = np.arange(12, dtype=np.uint8).reshape(3, 4) + index
            tag = label.encode("gb2312")
            sample_size = 10 + pixels.size
            handle.write(struct.pack("<I2sHH", sample_size, tag, 4, 3))
            handle.write(pixels.tobytes())


class GntConversionTests(unittest.TestCase):
    def test_train_and_test_share_label_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            _write_gnt(train_dir / "train.gnt", ["中", "国", "中", "中"])
            _write_gnt(test_dir / "test.gnt", ["国", "中", "未"])

            output = root / "converted"
            stats = convert_hwdb1(
                [train_dir],
                [test_dir],
                output,
                max_classes=0,
                max_train_per_class=2,
                max_test_per_class=2,
            )

            labels = json.loads((output / "labels.json").read_text(encoding="utf-8"))
            train_lines = (output / "train.tsv").read_text(encoding="utf-8").splitlines()
            test_lines = (output / "test.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(labels, {"0": "中", "1": "国"})
            self.assertEqual(stats.skipped_train_sample_limit, 1)
            self.assertEqual(stats.skipped_test_unknown_class, 1)
            self.assertEqual(len(train_lines), 3)
            self.assertEqual(len(test_lines), 2)
            self.assertTrue(all(line.rsplit("\t", 1)[1] in {"0", "1"} for line in test_lines))

    def test_invalid_source_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                convert_hwdb1(
                    [root / "missing"],
                    [root / "also_missing"],
                    root / "output",
                )

    def test_ascii_label_nul_bytes_are_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            _write_gnt(train_dir / "train.gnt", ["A"])
            _write_gnt(test_dir / "test.gnt", ["A"])
            output = root / "converted"
            stats = convert_hwdb1([train_dir], [test_dir], output)
            labels = json.loads((output / "labels.json").read_text(encoding="utf-8"))
            self.assertEqual(labels, {"0": "A"})
            self.assertEqual(stats.skipped_test_unknown_class, 0)

    def test_class_offset_selects_later_classes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            _write_gnt(train_dir / "train.gnt", ["中", "国", "中"])
            _write_gnt(test_dir / "test.gnt", ["国", "中"])
            output = root / "converted"
            stats = convert_hwdb1(
                [train_dir],
                [test_dir],
                output,
                class_offset=1,
                max_classes=1,
            )
            labels = json.loads((output / "labels.json").read_text(encoding="utf-8"))
            self.assertEqual(labels, {"0": "国"})
            self.assertEqual(stats.skipped_before_class_offset, 2)
            self.assertEqual(stats.train_samples, 1)


if __name__ == "__main__":
    unittest.main()

