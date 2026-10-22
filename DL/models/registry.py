"""
Maps a model name to its encoder and builds the full model. To add a model: write a new encoder
file next to the others, then add it to ENCODERS and DEFAULT_ENCODER_UNITS below.
"""
from __future__ import annotations

import keras

from DL.models import cnn, gru, lstm, mlp
from DL.models.backbone import EncoderBuilder, ModelSettings, build_trajectory_model

ENCODERS: dict[str, EncoderBuilder] = {
    "mlp": mlp.build_encoder,
    "cnn": cnn.build_encoder,
    "lstm": lstm.build_encoder,
    "gru": gru.build_encoder,
}

DEFAULT_ENCODER_UNITS: dict[str, int] = {
    "mlp": 128,
    "cnn": 32,
    "lstm": 64,
    "gru": 64,
}


def build_model(model_name: str, settings: ModelSettings) -> keras.Model:
    if model_name not in ENCODERS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(ENCODERS)}")
    return build_trajectory_model(model_name, ENCODERS[model_name], settings)
