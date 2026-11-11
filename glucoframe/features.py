"""Közös jellemzők a mélytanuláshoz: ugyanaz a sor a naplóból (tanítás) és élőben (futtatás).

Egy jellemzősor egy 3 perces lépés UTÁNI állapot:
  cgm         mg/dL  a lépés után mért szenzorérték
  iob         U      aktív inzulin a lépés után
  cho         g      a lépés alatt elfogyasztott szénhidrát
  basal_mult  -      a lépés alatt ténylegesen beadott bázis / basal_ss (a biztonsági réteg után)
  tod_sin, tod_cos   a napszak a lépés végén

A history() k. sora és a k. lépés utáni megfigyelés ugyanazt a sort adja (teszt garantálja),
így a naplóból vágott tanítóablak és a futás közben épített ablak bitre azonos. Ha a kettő
eltérne, a modell tanításkor mást látna, mint adagoláskor, és ez csendben rontaná.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from glucoframe.core.session import HISTORY_LEN

FEATURES = ("cgm", "iob", "cho", "basal_mult", "tod_sin", "tod_cos")


def _time_of_day(minute_of_day):
    angle = 2 * np.pi * np.asarray(minute_of_day, dtype=np.float64) / 1440
    return np.sin(angle), np.cos(angle)


def feature_frame(log, basal_ss):
    """Napló (SimSession.history() vagy a baseline CSV egy napja) -> jellemzők, soronként."""
    time = pd.to_datetime(log["time"])
    tod_sin, tod_cos = _time_of_day(time.dt.hour * 60 + time.dt.minute)
    frame = pd.DataFrame({
        "cgm": log["cgm"].to_numpy(np.float64),
        "iob": log["iob"].to_numpy(np.float64),
        "cho": log["cho"].to_numpy(np.float64),
        "basal_mult": log["basal"].to_numpy(np.float64) / basal_ss,
        "tod_sin": tod_sin,
        "tod_cos": tod_cos,
    })
    return frame.astype(np.float32)


def feature_row(obs):
    """Egy megfigyelés -> egy jellemzősor, ugyanabban a sorrendben, mint a FEATURES."""
    tod_sin, tod_cos = _time_of_day(obs["minute_of_day"])
    return np.array([obs["cgm_history"][-1], obs["iob"], obs["cho"],
                     obs["last_basal"] / obs["basal_ss"], tod_sin, tod_cos], dtype=np.float32)


class FeatureHistory:
    """Futás közbeni előzmény: az utolsó `length` jellemzősor, a tanítóablakkal azonos alakban."""

    def __init__(self, length=HISTORY_LEN):
        self.length = length
        self.reset()

    def reset(self):
        self.rows = []

    def push(self, obs):
        self.rows.append(feature_row(obs))
        del self.rows[:-self.length]

    def window(self):
        """(length, len(FEATURES)) float32; a nap elején a legrégebbi sorral kitöltve."""
        if not self.rows:
            raise RuntimeError("Üres előzmény: előbb push(obs) kell")
        rows = [self.rows[0]] * (self.length - len(self.rows)) + self.rows
        return np.stack(rows)


@dataclass
class Windows:
    past: np.ndarray               # (n, history, len(FEATURES)) float32
    future_basal_mult: np.ndarray  # (n, horizon) float32: a ténylegesen beadott bázis a horizonton
    future_bg: np.ndarray          # (n, horizon) float32: valódi BG a horizonton (célérték)
    now: np.ndarray                # (n,) int: a napló melyik sora a "most"


def windows_from_log(log, basal_ss, history=HISTORY_LEN, horizon=0, stride=1):
    """Egy nap naplója -> tanítóablakok. Csak teljes ablakok: az első a history-1. sornál végződik.

    Ugyanez az ablak futás közben: FeatureHistory(history).window() a `now`. lépés után.
    """
    features = feature_frame(log, basal_ss).to_numpy()
    basal_mult = features[:, FEATURES.index("basal_mult")]
    bg = log["bg"].to_numpy(np.float32)
    now = np.arange(history - 1, len(log) - horizon, stride)
    past = [features[k - history + 1:k + 1] for k in now]
    future_basal = [basal_mult[k + 1:k + 1 + horizon] for k in now]
    future_bg = [bg[k + 1:k + 1 + horizon] for k in now]
    width = len(FEATURES)
    return Windows(
        past=np.stack(past) if past else np.empty((0, history, width), np.float32),
        future_basal_mult=np.array(future_basal, np.float32).reshape(len(now), horizon),
        future_bg=np.array(future_bg, np.float32).reshape(len(now), horizon),
        now=now,
    )
