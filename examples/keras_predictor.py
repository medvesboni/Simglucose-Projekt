"""Betanított Keras-előrejelző -> predict(past, future_basal_mult, obs) a PredictiveController-hez.

A feature/DL ág mentési formátumát olvassa (DL/training/trainer.py, save_model_files):
    <run_dir>/model.keras   bemenetek: "past" (n, history, F), "future" (n, horizon, 1), opcionálisan "static" (n, 1)
    <run_dir>/config.json   past_features, norm_stats {jellemző: {mean, std}}, history, horizon,
                            target_scale_mgdl, use_static
A modell kimenete (BG_jövő - CGM_most) / target_scale_mgdl; ezt itt alakítjuk vissza mg/dL-re.
Ha a mentési formátum változik, csak ezt a fájlt kell követni.
"""
import json
import os
from pathlib import Path

import numpy as np

from glucoframe.features import FEATURES

BASAL_SS_SCALE = 100.0   # a DL/config.py-ból: a statikus bemenet basal_ss * 100


def load_keras_predictor(run_dir):
    """Visszaad: (predict, config). A config history és horizon értékét add a PredictiveController-nek."""
    os.environ.setdefault("KERAS_BACKEND", "torch")   # import előtt kell; a .[dl] a torch-ot hozza
    import keras

    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = keras.saving.load_model(run_dir / "model.keras")

    unknown = [f for f in config["past_features"] if f not in FEATURES]
    if unknown:
        raise ValueError(f"A keretrendszer nem ad ilyen jellemzőt: {unknown}; elérhető: {FEATURES}")
    columns = [FEATURES.index(f) for f in config["past_features"]]
    means = np.array([config["norm_stats"].get(f, {}).get("mean", 0.0) for f in config["past_features"]], np.float32)
    stds = np.array([config["norm_stats"].get(f, {}).get("std", 1.0) for f in config["past_features"]], np.float32)
    scale = float(config["target_scale_mgdl"])
    cgm = FEATURES.index("cgm")

    def predict(past, future_basal_mult, obs):
        inputs = {
            "past": ((past[:, :, columns] - means) / stds).astype(np.float32),
            "future": future_basal_mult[:, :, None].astype(np.float32),
        }
        if config.get("use_static"):
            inputs["static"] = np.full((len(past), 1), obs["basal_ss"] * BASAL_SS_SCALE, np.float32)
        scaled = keras.ops.convert_to_numpy(model(inputs, training=False))
        return scaled * scale + past[:, -1, cgm][:, None]

    return predict, config
