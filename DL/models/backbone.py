"""
The shared model structure. Only the encoder differs between models, so the comparison is fair.

    past (history, F) --> encoder ------------------------------+
    future (horizon, 1) --> Flatten --> Dense(32) --------------+--> Dense --> Dense --> Dense(horizon) --+
    static (1), optional ---------------------------------------+                                         +--> trajectory
    future (horizon, 1) --> Flatten --> Dense(horizon, linear, no bias) ----------------------------------+

The linear branch lets the planned basal reach the output directly (basal insulin effect is roughly
a weighted sum of past doses). Without it a network can predict well from the past alone and ignore
the basal input, which makes it useless for dosing. The nonlinear head learns state-dependent effects.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import keras
from keras import layers

EncoderBuilder = Callable[["keras.KerasTensor", int, float], "keras.KerasTensor"]

FUTURE_DENSE_UNITS: int = 32


@dataclass
class ModelSettings:
    history: int
    past_feature_count: int
    horizon: int
    use_static: bool
    encoder_units: int
    head_units: int
    dropout: float


def build_trajectory_model(name: str, build_encoder: EncoderBuilder, settings: ModelSettings) -> keras.Model:
    past = keras.Input((settings.history, settings.past_feature_count), name="past")
    future = keras.Input((settings.horizon, 1), name="future")
    inputs = {"past": past, "future": future}

    encoded_past = build_encoder(past, settings.encoder_units, settings.dropout)
    future_flat = layers.Flatten(name="future_flatten")(future)
    encoded_future = layers.Dense(FUTURE_DENSE_UNITS, activation="relu", name="future_dense")(future_flat)
    head_inputs = [encoded_past, encoded_future]

    if settings.use_static:
        static = keras.Input((1,), name="static")
        inputs["static"] = static
        head_inputs.append(static)

    x = layers.Concatenate(name="head_concat")(head_inputs)
    x = layers.Dense(settings.head_units, activation="relu", name="head_dense_1")(x)
    x = layers.Dropout(settings.dropout, name="head_dropout")(x)
    x = layers.Dense(settings.head_units, activation="relu", name="head_dense_2")(x)
    nonlinear_part = layers.Dense(settings.horizon, name="head_output")(x)

    linear_basal_part = layers.Dense(settings.horizon, use_bias=False, name="basal_linear")(future_flat)
    trajectory = layers.Add(name="trajectory")([nonlinear_part, linear_basal_part])
    return keras.Model(inputs, trajectory, name=name)
