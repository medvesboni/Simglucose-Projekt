"""Csak akkor fut, ha a Keras telepítve van (pip install -e .[dl]).

Egy kicsi modellt a feature/DL ág formátumában ment (model.keras + config.json), és végigviszi
a keretrendszeren: betöltés, élő jellemzők, MPC-döntés, közös kiértékelő.
"""
import json
import os

import numpy as np
import pytest

os.environ.setdefault("KERAS_BACKEND", "torch")
keras = pytest.importorskip("keras")

from examples.keras_predictor import load_keras_predictor  # noqa: E402
from glucoframe import evaluate  # noqa: E402
from glucoframe.predictive import PredictiveController  # noqa: E402

PAST_FEATURES = ["cgm", "iob", "cho", "basal_mult", "tod_sin", "tod_cos"]


def save_tiny_model(run_dir, use_static):
    past = keras.Input((20, len(PAST_FEATURES)), name="past")
    future = keras.Input((60, 1), name="future")
    inputs = {"past": past, "future": future}
    x = keras.layers.Flatten()(past)
    if use_static:
        inputs["static"] = keras.Input((1,), name="static")
        x = keras.layers.Concatenate()([x, inputs["static"]])
    out = keras.layers.Add()([keras.layers.Dense(60)(x),
                              keras.layers.Dense(60, use_bias=False)(keras.layers.Flatten()(future))])
    keras.Model(inputs, out).save(run_dir / "model.keras")
    stats = {f: {"mean": 1.0, "std": 2.0} for f in ("cgm", "iob", "cho")}
    config = {"past_features": PAST_FEATURES, "norm_stats": stats, "history": 20, "horizon": 60,
              "target_scale_mgdl": 50.0, "use_static": use_static, "target": "bg"}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize("use_static", [False, True])
def test_saved_keras_model_runs_through_the_framework(tmp_path, use_static):
    save_tiny_model(tmp_path, use_static)
    predict, config = load_keras_predictor(tmp_path)
    controller = PredictiveController(predict, horizon=config["horizon"], history=config["history"])
    df = evaluate.evaluate(controller, "dl", patients=["adult#001"], seeds=[5], hours=1)
    assert len(df) == 1 and 0 <= df["TIR"].iloc[0] <= 100
    assert controller.last_prediction.shape == (5, 60)


def test_adapter_normalizes_and_rescales(tmp_path):
    save_tiny_model(tmp_path, use_static=False)
    predict, _ = load_keras_predictor(tmp_path)
    model = keras.saving.load_model(tmp_path / "model.keras")
    past = np.random.default_rng(0).uniform(0, 200, (3, 20, 6)).astype(np.float32)
    future = np.full((3, 60), 1.5, np.float32)
    normalized = past.copy()
    normalized[:, :, :3] = (past[:, :, :3] - 1.0) / 2.0
    expected = keras.ops.convert_to_numpy(model({"past": normalized, "future": future[:, :, None]})) * 50
    np.testing.assert_allclose(predict(past, future, {"basal_ss": 0.02}),
                               expected + past[:, -1, 0][:, None], rtol=1e-5, atol=1e-3)
