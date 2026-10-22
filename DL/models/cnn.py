"""
1D CNN encoder: three causal convolutions (dilation 1, 2, 4) find short local patterns in the
past hour (rise / fall, post-meal peak). Output = the last time step + the mean over the window.
"""
from __future__ import annotations

import keras
from keras import layers

KERNEL_SIZE: int = 3


def build_encoder(past: keras.KerasTensor, units: int, dropout: float) -> keras.KerasTensor:
    x = layers.Conv1D(units, KERNEL_SIZE, padding="causal", dilation_rate=1, activation="relu", name="cnn_conv_1")(past)
    x = layers.Conv1D(units, KERNEL_SIZE, padding="causal", dilation_rate=2, activation="relu", name="cnn_conv_2")(x)
    x = layers.Conv1D(units, KERNEL_SIZE, padding="causal", dilation_rate=4, activation="relu", name="cnn_conv_3")(x)
    x = layers.Dropout(dropout, name="cnn_dropout")(x)

    # Cropping instead of a Lambda layer: a saved Lambda layer only loads with safe_mode=False.
    history_length = past.shape[1]
    last_step = layers.Cropping1D((history_length - 1, 0), name="cnn_crop_last")(x)
    last_step = layers.Flatten(name="cnn_last")(last_step)
    window_mean = layers.GlobalAveragePooling1D(name="cnn_mean")(x)
    return layers.Concatenate(name="cnn_output")([last_step, window_mean])
