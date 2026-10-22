"""LSTM encoder: two stacked LSTM layers, the final hidden state summarizes the past window."""
from __future__ import annotations

import keras
from keras import layers


def build_encoder(past: keras.KerasTensor, units: int, dropout: float) -> keras.KerasTensor:
    x = layers.LSTM(units, return_sequences=True, name="lstm_1")(past)
    x = layers.Dropout(dropout, name="lstm_dropout")(x)
    x = layers.LSTM(units, name="lstm_2")(x)
    return x
