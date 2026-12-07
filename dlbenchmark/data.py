from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


FASHION_CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


@dataclass
class DataBundle:
    name: str
    train_ds: Any
    validation_ds: Any
    test_ds: Any
    input_shape: tuple[int, int, int]
    num_classes: int
    train_count: int
    validation_count: int
    test_count: int
    class_names: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _binary_image_loader(
    path: tf.Tensor,
    label: tf.Tensor,
    input_size: int,
    invert: bool,
):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=1, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)
    if invert:
        image = 1.0 - image
    image = tf.image.resize(image, (input_size, input_size), antialias=True)
    image = tf.ensure_shape(image, (input_size, input_size, 1))
    return image, label


def _build_tf_dataset(
    paths: list[str],
    labels: list[int],
    input_size: int,
    batch_size: int,
    training: bool,
    seed: int,
    cache: bool,
    invert: bool = False,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices(
        (
            tf.constant(paths, dtype=tf.string),
            tf.constant(labels, dtype=tf.int32),
        )
    )
    dataset = dataset.map(
        lambda path, label: _binary_image_loader(
            path, label, input_size, invert
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if cache:
        dataset = dataset.cache()
    if training:
        dataset = dataset.shuffle(
            buffer_size=min(max(len(paths), 1), 10000),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.batch(batch_size, drop_remainder=False)
    return dataset.prefetch(tf.data.AUTOTUNE)


def _build_array_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(images), 10000),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _limit_arrays(
    images: np.ndarray,
    labels: np.ndarray,
    limit: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if limit <= 0 or limit >= len(images):
        return images, labels
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(images))[:limit]
    indices.sort()
    return images[indices], labels[indices]


def _split_train_validation(
    images: np.ndarray,
    labels: np.ndarray,
    validation_split: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0 <= validation_split < 1:
        raise ValueError("validation_split 必须在 [0, 1) 范围内")
    if validation_split == 0:
        empty_images = images[:0]
        empty_labels = labels[:0]
        return images, labels, empty_images, empty_labels

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(images))
    validation_count = max(1, int(round(len(images) * validation_split)))
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]
    return (
        images[train_indices],
        labels[train_indices],
        images[validation_indices],
        labels[validation_indices],
    )


def _load_keras_dataset(name: str) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    if name == "mnist":
        return tf.keras.datasets.mnist.load_data()
    if name == "fashion_mnist":
        return tf.keras.datasets.fashion_mnist.load_data()
    raise ValueError(f"不支持的 Keras 数据集: {name}")


def load_keras_benchmark(
    name: str,
    input_size: int,
    batch_size: int,
    validation_split: float,
    seed: int,
    max_train_samples: int,
    max_test_samples: int,
) -> DataBundle:
    (x_train, y_train), (x_test, y_test) = _load_keras_dataset(name)
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)
    x_train, y_train = _limit_arrays(x_train, y_train, max_train_samples, seed)
    x_test, y_test = _limit_arrays(x_test, y_test, max_test_samples, seed + 1)

    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    x_train = x_train[..., None]
    x_test = x_test[..., None]
    x_train = tf.image.resize(x_train, (input_size, input_size), antialias=True).numpy()
    x_test = tf.image.resize(x_test, (input_size, input_size), antialias=True).numpy()

    (
        x_train,
        y_train,
        x_validation,
        y_validation,
    ) = _split_train_validation(x_train, y_train, validation_split, seed)

    num_classes = int(max(y_train.max(), y_test.max())) + 1
    if name == "mnist":
        class_names = [str(index) for index in range(num_classes)]
    else:
        class_names = FASHION_CLASS_NAMES[:num_classes]

    train_ds = _build_array_dataset(x_train, y_train, batch_size, True, seed)
    validation_ds = _build_array_dataset(
        x_validation, y_validation, batch_size, False, seed
    )
    test_ds = _build_array_dataset(x_test, y_test, batch_size, False, seed + 1)
    return DataBundle(
        name=name,
        train_ds=train_ds,
        validation_ds=validation_ds,
        test_ds=test_ds,
        input_shape=(input_size, input_size, 1),
        num_classes=num_classes,
        train_count=len(x_train),
        validation_count=len(x_validation),
        test_count=len(x_test),
        class_names=class_names,
        metadata={
            "source": "tf.keras.datasets",
            "max_train_samples": max_train_samples,
            "max_test_samples": max_test_samples,
        },
    )


def read_manifest(manifest_path: Path) -> tuple[list[str], list[int]]:
    paths: list[str] = []
    labels: list[int] = []
    base_dir = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                path_value, label_value = line.rsplit("\t", 1)
                label = int(label_value)
            except (ValueError, IndexError) as exc:
                raise ValueError(
                    f"{manifest_path} 第 {line_number} 行格式错误，应为: 相对路径<TAB>标签ID"
                ) from exc
            path = Path(path_value)
            if not path.is_absolute():
                path = base_dir / path
            paths.append(str(path.resolve()))
            labels.append(label)
    if not paths:
        raise ValueError(f"数据清单为空: {manifest_path}")
    return paths, labels


def _split_lists(
    paths: list[str],
    labels: list[int],
    validation_split: float,
    seed: int,
) -> tuple[
    tuple[list[str], list[int]],
    tuple[list[str], list[int]],
]:
    if not 0 <= validation_split < 1:
        raise ValueError("validation_split 必须在 [0, 1) 范围内")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(paths))
    validation_count = (
        max(1, int(round(len(paths) * validation_split)))
        if validation_split > 0
        else 0
    )
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]
    return (
        ([paths[index] for index in train_indices], [labels[index] for index in train_indices]),
        (
            [paths[index] for index in validation_indices],
            [labels[index] for index in validation_indices],
        ),
    )


def load_hwdb1_benchmark(
    root: Path,
    input_size: int,
    batch_size: int,
    validation_split: float,
    seed: int,
    max_train_samples: int,
    max_test_samples: int,
    cache: bool,
) -> DataBundle:
    train_manifest = root / "train.tsv"
    test_manifest = root / "test.tsv"
    labels_path = root / "labels.json"
    for required in (train_manifest, test_manifest, labels_path):
        if not required.exists():
            raise FileNotFoundError(
                f"缺少 HWDB1 数据文件: {required}。请先运行 convert-hwdb1。"
            )

    train_paths, train_labels = read_manifest(train_manifest)
    test_paths, test_labels = read_manifest(test_manifest)
    train_paths, train_labels = _limit_arrays(
        np.asarray(train_paths, dtype=object),
        np.asarray(train_labels, dtype=np.int64),
        max_train_samples,
        seed,
    )
    test_paths, test_labels = _limit_arrays(
        np.asarray(test_paths, dtype=object),
        np.asarray(test_labels, dtype=np.int64),
        max_test_samples,
        seed + 1,
    )
    train_paths = train_paths.tolist()
    train_labels = train_labels.astype(int).tolist()
    test_paths = test_paths.tolist()
    test_labels = test_labels.astype(int).tolist()

    with labels_path.open("r", encoding="utf-8") as handle:
        raw_label_map = json.load(handle)
    label_map = {int(key): value for key, value in raw_label_map.items()}
    num_classes = len(label_map)
    invalid_train = sorted({value for value in train_labels if value < 0 or value >= num_classes})
    invalid_test = sorted({value for value in test_labels if value < 0 or value >= num_classes})
    if invalid_train or invalid_test:
        raise ValueError(
            f"HWDB1 标签越界: train={invalid_train[:10]}, test={invalid_test[:10]}, "
            f"num_classes={num_classes}"
        )

    (
        (train_paths, train_labels),
        (validation_paths, validation_labels),
    ) = _split_lists(
        train_paths,
        train_labels,
        validation_split,
        seed,
    )

    effective_cache = cache and len(train_paths) <= 100000
    train_ds = _build_tf_dataset(
        train_paths,
        train_labels,
        input_size,
        batch_size,
        True,
        seed,
        effective_cache,
        invert=True,
    )
    validation_ds = _build_tf_dataset(
        validation_paths,
        validation_labels,
        input_size,
        batch_size,
        False,
        seed,
        True,
        invert=True,
    )
    test_ds = _build_tf_dataset(
        test_paths,
        test_labels,
        input_size,
        batch_size,
        False,
        seed + 1,
        len(test_labels) <= 100000,
        invert=True,
    )
    return DataBundle(
        name="hwdb1",
        train_ds=train_ds,
        validation_ds=validation_ds,
        test_ds=test_ds,
        input_shape=(input_size, input_size, 1),
        num_classes=num_classes,
        train_count=len(train_paths),
        validation_count=len(validation_paths),
        test_count=len(test_labels),
        class_names=[str(label_map[index]) for index in range(num_classes)],
        metadata={
            "source": "CASIA-HWDB1 GNT",
            "manifest": str(root),
            "train_cache_enabled": effective_cache,
            "invert_images": True,
            "max_train_samples": max_train_samples,
            "max_test_samples": max_test_samples,
        },
    )


def load_data_bundle(
    dataset: str,
    hwdb1_root: Path,
    input_size: int,
    batch_size: int,
    validation_split: float,
    seed: int,
    max_train_samples: int,
    max_test_samples: int,
    cache: bool,
) -> DataBundle:
    if dataset in {"mnist", "fashion_mnist"}:
        return load_keras_benchmark(
            dataset,
            input_size,
            batch_size,
            validation_split,
            seed,
            max_train_samples,
            max_test_samples,
        )
    if dataset == "hwdb1":
        return load_hwdb1_benchmark(
            hwdb1_root,
            input_size,
            batch_size,
            validation_split,
            seed,
            max_train_samples,
            max_test_samples,
            cache,
        )
    raise ValueError(f"未知数据集: {dataset}")

