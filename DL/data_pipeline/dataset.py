"""
SplitData: the windows of one split (train / val / test) as typed numpy arrays, with save / load.
Plus the conversion to model inputs and targets.

One window is the moment right after step `now`:
    past    (history, n_features)  normalized PAST_FEATURES of the last hour
    future  (horizon, 1)           planned basal multiplier for the next 3 h (an input: the policy plans it)
    y       (horizon,)             true BG in mg/dL for the next 3 h
The model learns the change against the current CGM, scaled:  target = (y - cgm_now) / TARGET_SCALE_MGDL.
A model output of 0 therefore equals the "stays where it is" prediction.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from DL.config import BASAL_SS_SCALE, PROCESSED_DIR, TARGET_SCALE_MGDL

ModelInputs = dict[str, np.ndarray]  # keys match the keras.Input names: "past", "future", optional "static"


@dataclass
class SplitData:
    past: np.ndarray        # float32 (N, history, n_features)
    future: np.ndarray      # float32 (N, horizon, 1)
    y: np.ndarray           # float32 (N, horizon)
    cgm_now: np.ndarray     # float32 (N,)
    future_cho: np.ndarray  # float32 (N,)  carbs eaten inside the horizon (0 = no meal ahead)
    step: np.ndarray        # int16   (N,)  index of `now` inside its day
    patient: np.ndarray     # str     (N,)
    seed: np.ndarray        # int32   (N,)
    safety_on: np.ndarray   # bool    (N,)
    basal_ss: np.ndarray    # float32 (N,)  patient's steady-state basal, U/min

    def __len__(self) -> int:
        return len(self.y)

    def day_ids(self) -> np.ndarray:
        return np.char.add(np.char.add(self.patient.astype(str), "|"), self.seed.astype(str))

    def day_count(self) -> int:
        return len(np.unique(self.day_ids()))

    def subset(self, mask: np.ndarray) -> SplitData:
        values = {field.name: getattr(self, field.name)[mask] for field in fields(self)}
        return SplitData(**values)

    def save(self, path: Path) -> None:
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        np.savez_compressed(path, **values)

    @staticmethod
    def load(path: Path) -> SplitData:
        archive = np.load(path)
        values = {field.name: archive[field.name] for field in fields(SplitData)}
        return SplitData(**values)

    @staticmethod
    def concatenate(parts: list[SplitData]) -> SplitData:
        values = {}
        for field in fields(SplitData):
            values[field.name] = np.concatenate([getattr(part, field.name) for part in parts])
        return SplitData(**values)


def load_split(split_name: str, processed_dir: Path = PROCESSED_DIR) -> SplitData:
    return SplitData.load(processed_dir / f"{split_name}.npz")


def load_metadata(processed_dir: Path = PROCESSED_DIR) -> dict:
    return json.loads((processed_dir / "meta.json").read_text(encoding="utf-8"))


def keep_fraction_of_days(split: SplitData, fraction: float, seed: int) -> SplitData:
    """For learning curves: keeps a random `fraction` of the DAYS (never of the windows)."""
    if fraction >= 1.0:
        return split
    all_days = np.unique(split.day_ids())
    keep_count = max(1, int(round(len(all_days) * fraction)))
    rng = np.random.default_rng(seed)
    kept_days = rng.choice(all_days, size=keep_count, replace=False)
    mask = np.isin(split.day_ids(), kept_days)
    return split.subset(mask)


def make_model_inputs(split: SplitData, use_static: bool) -> ModelInputs:
    inputs: ModelInputs = {
        "past": split.past.astype(np.float32),
        "future": split.future.astype(np.float32),
    }
    if use_static:
        inputs["static"] = (split.basal_ss[:, None] * BASAL_SS_SCALE).astype(np.float32)
    return inputs


def make_targets(split: SplitData) -> np.ndarray:
    change = split.y - split.cgm_now[:, None]
    return (change / TARGET_SCALE_MGDL).astype(np.float32)


def targets_to_bg(scaled_prediction: np.ndarray, cgm_now: np.ndarray) -> np.ndarray:
    return scaled_prediction * TARGET_SCALE_MGDL + cgm_now[:, None]


def with_constant_basal(inputs: ModelInputs, multiplier: float) -> ModelInputs:
    """Same inputs, but the planned basal is `multiplier` for the whole horizon (an MPC candidate)."""
    changed = dict(inputs)
    changed["future"] = np.full_like(inputs["future"], multiplier)
    return changed


def flatten_inputs(inputs: ModelInputs) -> np.ndarray:
    columns = [values.reshape(len(values), -1) for values in inputs.values()]
    return np.hstack(columns)
