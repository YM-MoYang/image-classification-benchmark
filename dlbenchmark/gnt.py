from __future__ import annotations

import hashlib
import json
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


@dataclass
class GntSample:
    label: str
    width: int
    height: int
    image: np.ndarray


@dataclass
class ConversionStats:
    train_samples: int = 0
    test_samples: int = 0
    selected_classes: int = 0
    skipped_before_class_offset: int = 0
    skipped_train_class_limit: int = 0
    skipped_train_sample_limit: int = 0
    skipped_test_unknown_class: int = 0
    skipped_test_sample_limit: int = 0
    damaged_samples: int = 0
    train_per_class: dict[str, int] = field(default_factory=dict)
    test_per_class: dict[str, int] = field(default_factory=dict)


def collect_gnt_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".gnt":
            raise ValueError(f"不是 GNT 文件: {path}")
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"GNT 路径不存在: {path}")
    files = sorted(
        (item for item in path.rglob("*") if item.is_file() and item.suffix.lower() == ".gnt"),
        key=lambda item: item.relative_to(path).as_posix(),
    )
    if not files:
        raise FileNotFoundError(f"目录内没有 .gnt 文件: {path}")
    return files


def iter_gnt_file(path: Path) -> Iterator[GntSample]:
    with path.open("rb") as handle:
        while True:
            header = handle.read(10)
            if not header:
                break
            if len(header) != 10:
                raise ValueError(f"{path} 的 GNT 样本头不完整")

            sample_size, tag_bytes, width, height = struct.unpack("<I2sHH", header)
            if sample_size < 10 or width == 0 or height == 0:
                raise ValueError(f"{path} 包含非法 GNT 头: size={sample_size}, {width}x{height}")
            raw = handle.read(sample_size - 10)
            pixel_count = width * height
            if len(raw) < pixel_count:
                raise ValueError(
                    f"{path} 的图像数据不完整: 需要 {pixel_count} 字节，实际 {len(raw)}"
                )
            try:
                label = tag_bytes.decode("gb2312")
            except UnicodeDecodeError:
                label = tag_bytes.decode("gb2312", errors="replace")
            # GB2312 stores ASCII characters as one data byte followed by NUL.
            label = label.replace("\x00", "")
            if not label:
                raise ValueError(f"{path} 包含空标签")
            image = np.frombuffer(raw[:pixel_count], dtype=np.uint8).reshape(height, width)
            yield GntSample(label=label, width=width, height=height, image=image)


def _write_manifest(path: Path, entries: list[tuple[Path, int]], root: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for image_path, label in entries:
            relative = image_path.relative_to(root).as_posix()
            handle.write(f"{relative}\t{label}\n")


def _file_prefix(path: Path) -> str:
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{path.stem}_{digest}"


def convert_hwdb1(
    train_sources: list[Path],
    test_sources: list[Path],
    output_root: Path,
    class_offset: int = 0,
    max_classes: int = 0,
    max_train_per_class: int = 0,
    max_test_per_class: int = 0,
) -> ConversionStats:
    if (
        class_offset < 0
        or max_classes < 0
        or max_train_per_class < 0
        or max_test_per_class < 0
    ):
        raise ValueError("类别数和每类样本限制不能为负数")
    if not train_sources:
        raise ValueError("至少需要一个训练 GNT 文件或目录")
    if not test_sources:
        raise ValueError("至少需要一个测试 GNT 文件或目录")

    output_root.mkdir(parents=True, exist_ok=True)
    train_dir = output_root / "images" / "train"
    test_dir = output_root / "images" / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    label_to_id: dict[str, int] = {}
    id_to_label: dict[int, str] = {}
    class_positions: dict[str, int] = {}
    train_counts: defaultdict[int, int] = defaultdict(int)
    test_counts: defaultdict[int, int] = defaultdict(int)
    train_entries: list[tuple[Path, int]] = []
    test_entries: list[tuple[Path, int]] = []
    stats = ConversionStats()

    train_files = [file for source in train_sources for file in collect_gnt_files(source)]
    test_files = [file for source in test_sources for file in collect_gnt_files(source)]

    for gnt_path in train_files:
        prefix = _file_prefix(gnt_path)
        for sample_index, sample in enumerate(iter_gnt_file(gnt_path)):
            if sample.label not in class_positions:
                class_positions[sample.label] = len(class_positions)
            class_position = class_positions[sample.label]
            if class_position < class_offset:
                stats.skipped_before_class_offset += 1
                continue
            label_id = label_to_id.get(sample.label)
            if label_id is None:
                if max_classes and len(label_to_id) >= max_classes:
                    stats.skipped_train_class_limit += 1
                    continue
                label_id = len(label_to_id)
                label_to_id[sample.label] = label_id
                id_to_label[label_id] = sample.label
            if max_train_per_class and train_counts[label_id] >= max_train_per_class:
                stats.skipped_train_sample_limit += 1
                continue
            class_dir = train_dir / str(label_id)
            class_dir.mkdir(parents=True, exist_ok=True)
            image_path = class_dir / f"{prefix}_{sample_index:06d}.png"
            Image.fromarray(sample.image).save(image_path, format="PNG")
            train_entries.append((image_path, label_id))
            train_counts[label_id] += 1

    for gnt_path in test_files:
        prefix = _file_prefix(gnt_path)
        for sample_index, sample in enumerate(iter_gnt_file(gnt_path)):
            label_id = label_to_id.get(sample.label)
            if label_id is None:
                stats.skipped_test_unknown_class += 1
                continue
            if max_test_per_class and test_counts[label_id] >= max_test_per_class:
                stats.skipped_test_sample_limit += 1
                continue
            class_dir = test_dir / str(label_id)
            class_dir.mkdir(parents=True, exist_ok=True)
            image_path = class_dir / f"{prefix}_{sample_index:06d}.png"
            Image.fromarray(sample.image).save(image_path, format="PNG")
            test_entries.append((image_path, label_id))
            test_counts[label_id] += 1

    if not train_entries:
        raise ValueError("没有生成训练样本")
    if not test_entries:
        raise ValueError("没有生成测试样本；请检查训练/测试字符是否一致")

    _write_manifest(output_root / "train.tsv", train_entries, output_root)
    _write_manifest(output_root / "test.tsv", test_entries, output_root)
    with (output_root / "labels.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {str(key): value for key, value in id_to_label.items()},
            handle,
            ensure_ascii=False,
            indent=2,
        )

    stats.train_samples = len(train_entries)
    stats.test_samples = len(test_entries)
    stats.selected_classes = len(label_to_id)
    stats.train_per_class = {
        id_to_label[label_id]: count for label_id, count in sorted(train_counts.items())
    }
    stats.test_per_class = {
        id_to_label[label_id]: count for label_id, count in sorted(test_counts.items())
    }
    with (output_root / "conversion_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats.__dict__, handle, ensure_ascii=False, indent=2)
    return stats

