"""Checks that windows line up with the raw log: past ends at `now`, future and y start at `now + 1`."""
import numpy as np
import pandas as pd

from DL.data_pipeline.windowing import build_day_windows, compute_normalization, normalize

HISTORY = 4
HORIZON = 3


def make_day(row_count: int) -> pd.DataFrame:
    steps = np.arange(row_count, dtype=float)
    return pd.DataFrame({
        "cgm": 100 + steps, "bg": 200 + steps, "iob": steps, "cho": np.where(steps == 8, 50.0, 0.0),
        "basal_mult": steps / 10, "tod_sin": 0.0, "tod_cos": 1.0,
        "patient": "adult#001", "seed": 1000, "safety_on": False, "basal_ss": 0.02,
    })


def test_windows_are_aligned_with_the_log():
    day = make_day(12)
    windows = build_day_windows(day, day, HISTORY, HORIZON, stride=1, target_column="bg")

    first_now = HISTORY - 1
    assert windows.step[0] == first_now
    assert windows.past[0, -1, 0] == 100 + first_now          # last past row is `now`
    assert windows.cgm_now[0] == 100 + first_now
    assert windows.y[0, 0] == 200 + first_now + 1               # first target is `now + 1`
    assert windows.future[0, 0, 0] == np.float32((first_now + 1) / 10)
    assert windows.step[-1] == 12 - HORIZON - 1                 # last `now` with a full future


def test_future_cho_marks_meals_inside_the_horizon():
    day = make_day(12)
    windows = build_day_windows(day, day, HISTORY, HORIZON, stride=1, target_column="bg")
    for now, cho in zip(windows.step, windows.future_cho):
        meal_ahead = now + 1 <= 8 <= now + HORIZON
        assert (cho > 0) == meal_ahead


def test_shortest_day_gives_exactly_one_window():
    day = make_day(HISTORY + HORIZON)
    assert len(build_day_windows(day, day, HISTORY, HORIZON, stride=1, target_column="bg")) == 1
    too_short = make_day(HISTORY + HORIZON - 1)
    assert build_day_windows(too_short, too_short, HISTORY, HORIZON, stride=1, target_column="bg") is None


def test_normalization_uses_given_stats():
    day = make_day(12)
    stats = compute_normalization(day)
    normalized = normalize(day, stats)
    assert abs(normalized["cgm"].mean()) < 1e-9
    assert abs(normalized["cgm"].std() - 1) < 1e-9
