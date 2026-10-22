"""MLP encoder: flattens the past window. The simplest DL baseline for the other encoders."""
from __future__ import annotations

import keras
from keras import layers


def build_encoder(past: keras.KerasTensor, units: int, dropout: float) -> keras.KerasTensor:
    x = layers.Flatten(name="mlp_flatten")(past)
    x = layers.Dense(units, activation="relu", name="mlp_dense_1")(x)
    x = layers.Dropout(dropout, name="mlp_dropout")(x)
    x = layers.Dense(units // 2, activation="relu", name="mlp_dense_2")(x)
    return x
