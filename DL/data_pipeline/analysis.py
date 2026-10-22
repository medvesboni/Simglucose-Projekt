"""
Data quality report: is the data varied enough and large enough to train on?

build_report(days, name) returns a markdown text with: size, variety (unique meals / basal
sequences), BG distribution, basal coverage, how strongly basal changes BG at each horizon,
and the "stays where it is" baseline error. Used by scripts/analyze_data.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from DL.config import EVALUATION_HORIZONS_MINUTES, STEP_MINUTES

MEAL_FREE_LOOKBACK_STEPS: int = 60  # 3 h without meals before the window counts as "meal free"


def percent(mask: pd.Series | np.ndarray) -> str:
    return f"{100 * np.mean(mask):.2f}%"


def constant_segment_lengths(basal_multiplier: np.ndarray) -> np.ndarray:
    """Lengths (in steps) of the runs where the basal does not change."""
    changes = np.abs(np.diff(basal_multiplier)) > 1e-9
    starts = np.flatnonzero(np.r_[True, changes])
    ends = np.r_[starts[1:], len(basal_multiplier)]
    return ends - starts


def basal_effect_correlation(days: pd.DataFrame, horizon_steps: int, meal_free_only: bool) -> tuple[float, int]:
    """corr(mean basal multiplier over [t, t+h), BG(t+h) - BG(t)), sampled every 10 steps.

    Negative = more insulin gives lower BG. Close to 0 = the model cannot learn the basal effect.
    """
    mean_basal_values, bg_changes = [], []
    for _, day in days.groupby("day_id", sort=False):
        multiplier = day["basal_mult"].to_numpy()
        bg = day["bg"].to_numpy()
        cho = day["cho"].to_numpy()
        if len(multiplier) <= horizon_steps:
            continue

        multiplier_cumsum = np.r_[0, np.cumsum(multiplier)]
        cho_cumsum = np.r_[0, np.cumsum(cho)]
        starts = np.arange(0, len(multiplier) - horizon_steps, 10)
        if meal_free_only:
            lookback_start = np.maximum(starts - MEAL_FREE_LOOKBACK_STEPS, 0)
            carbs_in_window = cho_cumsum[starts + horizon_steps] - cho_cumsum[lookback_start]
            starts = starts[carbs_in_window == 0]

        mean_basal = (multiplier_cumsum[starts + horizon_steps] - multiplier_cumsum[starts]) / horizon_steps
        mean_basal_values.append(mean_basal)
        bg_changes.append(bg[starts + horizon_steps] - bg[starts])

    x = np.concatenate(mean_basal_values)
    y = np.concatenate(bg_changes)
    if len(x) < 10:
        return float("nan"), len(x)
    return float(np.corrcoef(x, y)[0, 1]), len(x)


def persistence_error(days: pd.DataFrame, horizon_steps: int) -> tuple[float, float]:
    """RMSE and MAE of predicting BG(t+h) = CGM(t)."""
    errors = []
    for _, day in days.groupby("day_id", sort=False):
        cgm = day["cgm"].to_numpy()
        bg = day["bg"].to_numpy()
        if len(cgm) > horizon_steps:
            errors.append(bg[horizon_steps:] - cgm[:-horizon_steps])
    error = np.concatenate(errors)
    return float(np.sqrt(np.mean(error ** 2))), float(np.mean(np.abs(error)))


def size_section(days: pd.DataFrame) -> list[str]:
    by_day = days.groupby("day_id", sort=False)
    day_lengths = by_day.size()
    safety_days = by_day["safety_on"].first().mean() * 100
    return [
        "## Size",
        f"- days: **{by_day.ngroups}**, patients: {days['patient'].nunique()}, steps: {len(days):,}",
        f"- simulated hours: {len(days) * STEP_MINUTES / 60:,.0f}",
        f"- days that ended early (BG < 10 or > 600): {(day_lengths < day_lengths.max()).sum()}",
        f"- safety layer on for {safety_days:.0f}% of days, it intervened in {percent(days['safety_triggered'])} of steps",
        "",
    ]


def variety_section(days: pd.DataFrame) -> list[str]:
    meal_signatures = set()
    basal_signatures = set()
    for _, day in days.groupby("day_id", sort=False):
        meals = day[day["cho"] > 0]
        meal_signatures.add(tuple(zip(meals["step"], meals["cho"].round(1))))
        basal_signatures.add(tuple(day["basal_mult"].to_numpy()[::10].round(3)))
    day_count = days["day_id"].nunique()
    return [
        "## Variety",
        f"- unique meal scenarios: **{len(meal_signatures)}** / {day_count} days",
        f"- unique basal sequences: **{len(basal_signatures)}** / {day_count} days",
        "  (if these are much smaller than the day count, the days are copies of each other)",
        "",
    ]


def bg_section(days: pd.DataFrame) -> list[str]:
    bg = days["bg"]
    in_range = (bg >= 70) & (bg <= 180)
    return [
        "## BG distribution (true BG)",
        f"- min {bg.min():.0f}, max {bg.max():.0f}, mean {bg.mean():.0f} mg/dL",
        f"- <54: {percent(bg < 54)}, <70: {percent(bg < 70)}, 70-180: {percent(in_range)}, "
        f">180: {percent(bg > 180)}, >250: {percent(bg > 250)}",
        "",
    ]


def basal_coverage_section(days: pd.DataFrame) -> list[str]:
    multiplier = days["basal_mult"]
    buckets = [
        ("0 (suspended)", multiplier == 0),
        ("0-0.5", (multiplier > 0) & (multiplier < 0.5)),
        ("0.5-0.9", (multiplier >= 0.5) & (multiplier < 0.9)),
        ("0.9-1.1", (multiplier >= 0.9) & (multiplier <= 1.1)),
        ("1.1-2", (multiplier > 1.1) & (multiplier <= 2)),
        (">2", multiplier > 2),
    ]
    bucket_text = ", ".join(f"{label}: {percent(mask)}" for label, mask in buckets)

    segment_lengths = []
    for _, day in days.groupby("day_id", sort=False):
        segment_lengths.append(constant_segment_lengths(day["basal_mult"].to_numpy()))
    segment_minutes = np.concatenate(segment_lengths) * STEP_MINUTES
    return [
        "## Basal coverage (basal / steady-state basal)",
        f"- {bucket_text}",
        f"- constant-basal segments: median {np.median(segment_minutes):.0f} min, "
        f"max {segment_minutes.max():.0f} min, >= 2 h: {percent(segment_minutes >= 120)}",
        "",
    ]


def basal_effect_section(days: pd.DataFrame) -> list[str]:
    lines = [
        "## How strongly does basal change BG?",
        "| horizon | correlation, all windows | correlation, meal-free windows (count) |",
        "|---|---|---|",
    ]
    for minutes in EVALUATION_HORIZONS_MINUTES:
        steps = minutes // STEP_MINUTES
        all_windows, _ = basal_effect_correlation(days, steps, meal_free_only=False)
        meal_free, meal_free_count = basal_effect_correlation(days, steps, meal_free_only=True)
        lines.append(f"| {minutes} min | {all_windows:+.3f} | {meal_free:+.3f} ({meal_free_count}) |")
    lines.append("Negative = more insulin gives lower BG. Close to 0 = not learnable.")
    lines.append("")
    return lines


def persistence_section(days: pd.DataFrame) -> list[str]:
    lines = [
        "## Baseline: 'stays where it is' (BG(t+h) = CGM(t))",
        "| horizon | RMSE mg/dL | MAE mg/dL |",
        "|---|---|---|",
    ]
    for minutes in EVALUATION_HORIZONS_MINUTES:
        rmse, mae = persistence_error(days, minutes // STEP_MINUTES)
        lines.append(f"| {minutes} min | {rmse:.1f} | {mae:.1f} |")
    sensor_noise = np.sqrt(np.mean((days["cgm"] - days["bg"]) ** 2))
    lines.append(f"\nSensor noise (CGM vs true BG) RMSE: {sensor_noise:.1f} mg/dL.")
    return lines


def build_report(days: pd.DataFrame, name: str) -> str:
    lines = [f"# Data report: {name}", ""]
    lines += size_section(days)
    lines += variety_section(days)
    lines += bg_section(days)
    lines += basal_coverage_section(days)
    lines += basal_effect_section(days)
    lines += persistence_section(days)
    return "\n".join(lines)
