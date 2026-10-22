"""
Loads simulated days into one DataFrame and assigns each day to train / val / test.

load_days() reads either the raw folder written by generation.py or one legacy CSV
(the old baseline.py --explore output) and adds: day_id, step, basal_mult, tod_sin, tod_cos.
assign_splits() splits by DAY, stratified per patient. Splitting by window instead would put
overlapping windows of the same day into train and test (data leakage).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from DL.config import RAW_DIR, STEP_MINUTES

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
DEFAULT_SPLIT_FRACTIONS: tuple[float, float, float] = (0.70, 0.15, 0.15)


def steady_state_basal_by_patient() -> dict[str, float]:
    """Same formula as SimSession.basal_ss (U/min)."""
    from simglucose.controller.basal_bolus_ctrller import BBController

    params = BBController().patient_params
    basal_by_patient: dict[str, float] = {}
    for _, row in params.iterrows():
        basal_by_patient[row.Name] = float(row.u2ss * row.BW / 6000)
    return basal_by_patient


def read_raw_files(source: Path) -> pd.DataFrame:
    if source.is_dir():
        files = sorted(source.glob("*.csv.gz"))
        if len(files) == 0:
            raise FileNotFoundError(f"No data in {source}. Run scripts/generate_data.py first.")
        frames = [pd.read_csv(file) for file in files]
        return pd.concat(frames, ignore_index=True)
    return pd.read_csv(source)


def load_days(source: Path = RAW_DIR) -> pd.DataFrame:
    days = read_raw_files(Path(source))

    is_legacy_format = "basal_ss" not in days.columns
    if is_legacy_format:
        days["basal_ss"] = days["patient"].map(steady_state_basal_by_patient())
        days["basal_mult"] = days["basal"] / days["basal_ss"]
    if "safety_on" not in days.columns:
        days["safety_on"] = False

    days["day_id"] = days["patient"] + "|" + days["seed"].astype(str)
    days["step"] = days.groupby("day_id").cumcount()

    # A log row is written AFTER its step, so row k ends at minute (k + 1) * 3.
    minute_of_day = (days["step"] + 1) * STEP_MINUTES % 1440
    days["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    days["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    days["safety_triggered"] = days["safety_triggered"].astype(bool)
    return days


def assign_splits(day_ids: list[str], fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
                  seed: int = 0) -> dict[str, str]:
    """Returns {day_id: "train" | "val" | "test"}."""
    sorted_day_ids = sorted(set(day_ids))
    days_by_patient: dict[str, list[str]] = {}
    for day_id in sorted_day_ids:
        patient = day_id.split("|")[0]
        days_by_patient.setdefault(patient, []).append(day_id)

    rng = np.random.default_rng(seed)
    split_of_day: dict[str, str] = {}
    for patient in sorted(days_by_patient):
        patient_days = np.array(days_by_patient[patient])
        rng.shuffle(patient_days)

        day_count = len(patient_days)
        val_count = 0
        test_count = 0
        if day_count >= 3:
            val_count = max(1, round(day_count * fractions[1]))
            test_count = max(1, round(day_count * fractions[2]))

        for position, day_id in enumerate(patient_days):
            if position < test_count:
                split_of_day[str(day_id)] = "test"
            elif position < test_count + val_count:
                split_of_day[str(day_id)] = "val"
            else:
                split_of_day[str(day_id)] = "train"
    return split_of_day
