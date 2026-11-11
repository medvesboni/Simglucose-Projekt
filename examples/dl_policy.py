"""Betanított DL-előrejelző mint policy a közös kiértékelőhöz.

python -m glucoframe.evaluate examples.dl_policy:policy --name dl --out results/dl.csv

Modellmappa: a DL_MODEL környezeti változóval (alapértelmezés: DL/saved_models/gru_s1).
DL_DECIDE_EVERY: ennyi lépésenként dönt újra (alapértelmezés 1 = 3 percenként).
"""
import os

from examples.keras_predictor import load_keras_predictor
from glucoframe.predictive import PredictiveController

_predict, _config = load_keras_predictor(os.environ.get("DL_MODEL", "DL/saved_models/gru_s1"))

policy = PredictiveController(_predict, horizon=_config["horizon"], history=_config["history"],
                              decide_every=int(os.environ.get("DL_DECIDE_EVERY", "1")))
