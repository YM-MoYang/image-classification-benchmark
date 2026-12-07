from __future__ import annotations

from typing import Callable

from tensorflow.keras import Input, Model, Sequential
from tensorflow.keras.layers import (
    Activation,
    Add,
    AveragePooling2D,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    MaxPooling2D,
)

from dlbenchmark.constants import MODEL_NAMES


def mlp(input_shape=(64, 64, 1), num_classes=10):
    return Sequential(
        [
            Flatten(input_shape=input_shape),
            Dense(256, activation="relu"),
            Dropout(0.2),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(num_classes, activation="softmax"),
        ],
        name="mlp",
    )


def lenet5(input_shape=(64, 64, 1), num_classes=10):
    return Sequential(
        [
            Conv2D(6, 5, activation="tanh", padding="same", input_shape=input_shape),
            AveragePooling2D(2, strides=2),
            Conv2D(16, 5, activation="tanh"),
            AveragePooling2D(2, strides=2),
            Flatten(),
            Dense(120, activation="tanh"),
            Dense(84, activation="tanh"),
            Dense(num_classes, activation="softmax"),
        ],
        name="lenet5",
    )


def alexnet_light(input_shape=(64, 64, 1), num_classes=10):
    return Sequential(
        [
            Conv2D(32, 5, strides=2, padding="same", activation="relu", input_shape=input_shape),
            MaxPooling2D(3, strides=2, padding="same"),
            Conv2D(64, 3, padding="same", activation="relu"),
            MaxPooling2D(3, strides=2, padding="same"),
            Conv2D(128, 3, padding="same", activation="relu"),
            Conv2D(128, 3, padding="same", activation="relu"),
            MaxPooling2D(3, strides=2, padding="same"),
            Flatten(),
            Dense(1024, activation="relu"),
            Dropout(0.5),
            Dense(512, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ],
        name="alexnet_light",
    )


def _inception_module(x, filters):
    f1, f3, f5 = filters
    conv1 = Conv2D(f1, 1, padding="same", activation="relu")(x)
    conv3 = Conv2D(f3, 3, padding="same", activation="relu")(x)
    conv5 = Conv2D(f5, 5, padding="same", activation="relu")(x)
    pool = MaxPooling2D(3, strides=1, padding="same")(x)
    pool = Conv2D(f1, 1, padding="same", activation="relu")(pool)
    return Concatenate()([conv1, conv3, conv5, pool])


def googlenet_light(input_shape=(64, 64, 1), num_classes=10):
    inputs = Input(shape=input_shape)
    x = Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = MaxPooling2D(2, strides=2, padding="same")(x)
    x = _inception_module(x, (32, 64, 32))
    x = _inception_module(x, (64, 128, 64))
    x = MaxPooling2D(2, strides=2, padding="same")(x)
    x = _inception_module(x, (64, 128, 64))
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name="googlenet_light")


def _residual_block(x, filters, stride=1):
    shortcut = x
    if stride != 1 or x.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, strides=stride, padding="valid")(shortcut)
        shortcut = BatchNormalization()(shortcut)
    x = Conv2D(filters, 3, strides=stride, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Conv2D(filters, 3, strides=1, padding="same")(x)
    x = BatchNormalization()(x)
    x = Add()([x, shortcut])
    return Activation("relu")(x)


def resnet18_light(input_shape=(64, 64, 1), num_classes=10):
    inputs = Input(shape=input_shape)
    x = Conv2D(32, 3, padding="same")(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling2D(3, strides=2, padding="same")(x)
    x = _residual_block(x, 32)
    x = _residual_block(x, 32)
    x = _residual_block(x, 64, 2)
    x = _residual_block(x, 64)
    x = _residual_block(x, 128, 2)
    x = _residual_block(x, 128)
    x = GlobalAveragePooling2D()(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name="resnet18_light")


MODEL_BUILDERS: dict[str, Callable] = {
    "mlp": mlp,
    "lenet5": lenet5,
    "alexnet": alexnet_light,
    "googlenet": googlenet_light,
    "resnet18": resnet18_light,
}


def build_model(name: str, input_shape=(64, 64, 1), num_classes=10):
    if name not in MODEL_BUILDERS:
        raise ValueError(f"未知模型: {name}; 可选值: {', '.join(MODEL_NAMES)}")
    return MODEL_BUILDERS[name](input_shape=input_shape, num_classes=num_classes)

