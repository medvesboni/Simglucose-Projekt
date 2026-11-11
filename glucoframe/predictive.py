"""Glükóz-előrejelzőből adagoló policy (MPC-szerű): a DL-megoldás adaptere a közös kiértékelőhöz.

Minden döntésnél végigjósolja a jelölt bázisszorzókat (a horizonton végig tartva), és azt
választja, amelyiknél a jósolt görbe a legjobban a 70-180 mg/dL sávban marad. A modell
bármi lehet (Keras, PyTorch, numpy); a keretrendszer csak ezt a függvényt hívja:

    predict(past, future_basal_mult, obs) -> jósolt BG, mg/dL
        past               (n, history, len(FEATURES)) float32, NEM normalizált (lásd features.py)
        future_basal_mult  (n, horizon) float32, minden sor egy jelölt, végig ugyanazzal az értékkel
        obs                az aktuális megfigyelés (pl. basal_ss a statikus bemenethez)
        visszatérés        (n, horizon) valódi BG mg/dL-ben (nem skálázva, nem különbségként)

A normalizálás és a kimenet visszaskálázása a modell gazdájáé, mert ő tudja, hogyan tanította.
"""
import numpy as np

from glucoframe.core.session import BASAL_RANGE, HISTORY_LEN
from glucoframe.features import FeatureHistory

DEFAULT_CANDIDATES = (0.0, 0.5, 1.0, 1.5, 2.0)
DEFAULT_HORIZON = 60      # 3 óra: a bázis hatása 2-3 óra múlva jelenik meg
LOW_WEIGHT = 5.0          # a hipó ötször rosszabb, mint a hiper (mint a "tir" jutalomban)


def band_cost(bg):
    """Mennyire lóg ki a jósolt görbe a 70-180 sávból (mg/dL-lépés); a hipót erősebben bünteti."""
    bg = np.asarray(bg, dtype=np.float64)
    return float(LOW_WEIGHT * np.clip(70 - bg, 0, None).sum() + np.clip(bg - 180, 0, None).sum())


class PredictiveController:
    """policy(obs) -> bázis (U/perc), állapotot tart: reset() és observe() a core.run_episode-hoz."""

    def __init__(self, predict, candidates=DEFAULT_CANDIDATES, horizon=DEFAULT_HORIZON,
                 history=HISTORY_LEN, decide_every=1, cost=band_cost):
        self.candidates = np.asarray(candidates, dtype=np.float32)
        if self.candidates.ndim != 1 or len(self.candidates) == 0:
            raise ValueError("Legalább egy jelölt szorzó kell")
        if self.candidates.min() < 0 or self.candidates.max() > BASAL_RANGE:
            raise ValueError(f"A jelöltek 0 és {BASAL_RANGE} közé kell essenek (× basal_ss)")
        self.predict = predict
        self.horizon = horizon
        self.decide_every = decide_every
        self.cost = cost
        self.history = FeatureHistory(history)
        self.reset()

    def reset(self):
        """Új epizód: előzmény és döntés törlése (a run_episode hívja)."""
        self.history.reset()
        self.calls = 0
        self.multiplier = 1.0
        self.last_costs = None
        self.last_prediction = None

    def observe(self, obs):
        """Döntés nélküli lépés: csak az előzményt frissíti (a run_episode hívja)."""
        self.history.push(obs)

    def __call__(self, obs):
        self.history.push(obs)
        if self.calls % self.decide_every == 0:
            self.multiplier = self._decide(obs)
        self.calls += 1
        return obs["basal_ss"] * self.multiplier

    def _decide(self, obs):
        n = len(self.candidates)
        past = np.repeat(self.history.window()[None], n, axis=0)
        future = np.repeat(self.candidates[:, None], self.horizon, axis=1)
        prediction = np.asarray(self.predict(past, future, obs), dtype=np.float64)
        if prediction.shape != (n, self.horizon):
            raise ValueError(f"A predict alakja {prediction.shape}, várt: {(n, self.horizon)}")
        if not np.isfinite(prediction).all():
            raise ValueError("A predict nem véges értéket adott")
        costs = [self.cost(row) for row in prediction]
        # Döntetlennél a nyugalmi bázishoz legközelebbi szorzó: ok nélkül ne térjen el tőle.
        best = min(range(n), key=lambda i: (costs[i], abs(self.candidates[i] - 1.0)))
        self.last_costs, self.last_prediction = costs, prediction
        return float(self.candidates[best])
