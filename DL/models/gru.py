"""GRU encoder: same structure as lstm.py with GRU cells (fewer parameters, trains faster)."""
from __future__ import annotations

import keras
from keras import layers


def build_encoder(past: keras.KerasTensor, units: int, dropout: float) -> keras.KerasTensor:
    x = layers.GRU(units, return_sequences=True, name="gru_1")(past)
    x = layers.Dropout(dropout, name="gru_dropout")(x)
    x = layers.GRU(units, name="gru_2")(x)
    return x
