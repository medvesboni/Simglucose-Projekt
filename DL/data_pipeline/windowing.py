"""
Cuts the loaded days into training windows (see dataset.py for what one window contains).

compute_normalization() uses the TRAIN rows only; the same statistics are saved to meta.json,
because the policy has to normalize its live inputs exactly the same way.
build_split() turns all days of one split into a SplitData.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from DL.config import FUTURE_FEATURES, NORMALIZED_FEATURES, PAST_FEATURES
from DL.data_pipeline.dataset import SplitData


@dataclass
class FeatureStats:
    mean: float
    std: float


def compute_normalization(train_rows: pd.DataFrame) -> dict[str, FeatureStats]:
    stats: dict[str, FeatureStats] = {}
    for feature in NORMALIZED_FEATURES:
        std = float(train_rows[feature].std())
        if std == 0:
            std = 1.0
        stats[feature] = FeatureStats(mean=float(train_rows[feature].mean()), std=std)
    return stats


def stats_to_dict(stats: dict[str, FeatureStats]) -> dict[str, dict[str, float]]:
    return {feature: asdict(value) for feature, value in stats.items()}


def normalize(rows: pd.DataFrame, stats: dict[str, FeatureStats]) -> pd.DataFrame:
    normalized = rows.copy()
    for feature, value in stats.items():
        normalized[feature] = (rows[feature] - value.mean) / value.std
    return normalized


def build_day_windows(day: pd.DataFrame, day_normalized: pd.DataFrame, history: int, horizon: int,
                      stride: int, target_column: str) -> SplitData | None:
    """Log row k = basal given during step k + BG/CGM measured after it. `now` = after row `now`."""
    row_count = len(day)
    last_now = row_count - horizon - 1  # last moment that still has a full future
    first_now = history - 1
    if last_now < first_now:
        return None

    past_values = day_normalized[PAST_FEATURES].to_numpy(np.float32)
    future_values = day[FUTURE_FEATURES].to_numpy(np.float32)
    target_values = day[target_column].to_numpy(np.float32)
    cgm_values = day["cgm"].to_numpy(np.float32)
    cho_values = day["cho"].to_numpy(np.float32)

    past, future, y, cgm_now, future_cho, steps = [], [], [], [], [], []
    for now in range(first_now, last_now + 1, stride):
        past.append(past_values[now - history + 1: now + 1])
        future.append(future_values[now + 1: now + 1 + horizon])
        y.append(target_values[now + 1: now + 1 + horizon])
        cgm_now.append(cgm_values[now])
        future_cho.append(cho_values[now + 1: now + 1 + horizon].sum())
        steps.append(now)

    window_count = len(steps)
    return SplitData(
        past=np.stack(past),
        future=np.stack(future),
        y=np.stack(y),
        cgm_now=np.array(cgm_now, dtype=np.float32),
        future_cho=np.array(future_cho, dtype=np.float32),
        step=np.array(steps, dtype=np.int16),
        patient=np.array([day["patient"].iloc[0]] * window_count),
        seed=np.full(window_count, int(day["seed"].iloc[0]), dtype=np.int32),
        safety_on=np.full(window_count, bool(day["safety_on"].iloc[0])),
        basal_ss=np.full(window_count, float(day["basal_ss"].iloc[0]), dtype=np.float32),
    )


def build_split(days: pd.DataFrame, days_normalized: pd.DataFrame, history: int, horizon: int,
                stride: int, target_column: str) -> SplitData | None:
    parts: list[SplitData] = []
    for _, day in days.groupby("day_id", sort=True):
        day_normalized = days_normalized.loc[day.index]
        windows = build_day_windows(day, day_normalized, history, horizon, stride, target_column)
        if windows is not None:
            parts.append(windows)
    if len(parts) == 0:
        return None
    return SplitData.concatenate(parts)
