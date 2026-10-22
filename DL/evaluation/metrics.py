"""
Evaluates any predictor (baseline or neural network) with the same metrics.

A Predictor is a function: ModelInputs -> scaled prediction (N, horizon), see dataset.py.
evaluate_predictor() returns an EvaluationResult with:
  - RMSE / MAE per horizon (30, 60, 120, 180 min), also on meal-free windows only
  - hypoglycemia detection in the first hour (precision / recall)
  - basal effect: predicted BG at 3 h with 2x basal minus with 0.5x basal. It must be negative,
    otherwise the MPC policy cannot dose with the model.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from DL.config import EVALUATION_HORIZONS_MINUTES, HYPO_THRESHOLD_MGDL, STEP_MINUTES
from DL.data_pipeline.dataset import ModelInputs, SplitData, targets_to_bg, with_constant_basal

Predictor = Callable[[ModelInputs], np.ndarray]

HYPO_WINDOW_MINUTES: int = 60
LOW_BASAL_MULTIPLIER: float = 0.5
HIGH_BASAL_MULTIPLIER: float = 2.0


@dataclass
class HorizonError:
    minutes: int
    rmse: float
    mae: float
    rmse_meal_free: float


@dataclass
class EvaluationResult:
    horizons: list[HorizonError]
    rmse_whole_trajectory: float
    hypo_precision: float
    hypo_recall: float
    hypo_rate: float
    basal_effect_mgdl: float
    basal_effect_correct_sign: float
    window_count: int

    def at(self, minutes: int) -> HorizonError:
        for horizon in self.horizons:
            if horizon.minutes == minutes:
                return horizon
        raise KeyError(f"No horizon of {minutes} min")

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(values: dict) -> EvaluationResult:
        horizons = [HorizonError(**horizon) for horizon in values["horizons"]]
        other_values = {key: value for key, value in values.items() if key != "horizons"}
        return EvaluationResult(horizons=horizons, **other_values)


def rmse(errors: np.ndarray) -> float:
    if errors.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(errors ** 2)))


def horizon_errors(y_true: np.ndarray, y_pred: np.ndarray, future_cho: np.ndarray) -> list[HorizonError]:
    meal_free = future_cho == 0
    results: list[HorizonError] = []
    for minutes in EVALUATION_HORIZONS_MINUTES:
        column = minutes // STEP_MINUTES - 1
        if column >= y_true.shape[1]:
            continue
        errors = y_pred[:, column] - y_true[:, column]
        results.append(HorizonError(
            minutes=minutes,
            rmse=rmse(errors),
            mae=float(np.mean(np.abs(errors))),
            rmse_meal_free=rmse(errors[meal_free]),
        ))
    return results


def hypo_detection(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """(precision, recall, rate) of 'BG goes below 70 within the first hour'."""
    columns = min(HYPO_WINDOW_MINUTES // STEP_MINUTES, y_true.shape[1])
    actual_hypo = y_true[:, :columns].min(axis=1) < HYPO_THRESHOLD_MGDL
    predicted_hypo = y_pred[:, :columns].min(axis=1) < HYPO_THRESHOLD_MGDL
    true_positives = np.sum(actual_hypo & predicted_hypo)
    precision = true_positives / max(predicted_hypo.sum(), 1)
    recall = true_positives / max(actual_hypo.sum(), 1)
    return float(precision), float(recall), float(actual_hypo.mean())


def basal_effect(predict: Predictor, inputs: ModelInputs, cgm_now: np.ndarray) -> tuple[float, float]:
    """(mean BG difference at the last step, share of windows with the correct, negative sign)."""
    low_inputs = with_constant_basal(inputs, LOW_BASAL_MULTIPLIER)
    high_inputs = with_constant_basal(inputs, HIGH_BASAL_MULTIPLIER)
    bg_with_low_basal = targets_to_bg(predict(low_inputs), cgm_now)
    bg_with_high_basal = targets_to_bg(predict(high_inputs), cgm_now)
    difference = bg_with_high_basal[:, -1] - bg_with_low_basal[:, -1]
    return float(difference.mean()), float((difference < 0).mean())


def evaluate_predictor(predict: Predictor, inputs: ModelInputs, split: SplitData) -> EvaluationResult:
    y_pred = targets_to_bg(predict(inputs), split.cgm_now)
    precision, recall, rate = hypo_detection(split.y, y_pred)
    effect_mgdl, correct_sign = basal_effect(predict, inputs, split.cgm_now)
    return EvaluationResult(
        horizons=horizon_errors(split.y, y_pred, split.future_cho),
        rmse_whole_trajectory=rmse(y_pred - split.y),
        hypo_precision=precision,
        hypo_recall=recall,
        hypo_rate=rate,
        basal_effect_mgdl=effect_mgdl,
        basal_effect_correct_sign=correct_sign,
        window_count=len(split),
    )


def format_result_line(name: str, result: EvaluationResult) -> str:
    rmse_values = " ".join(f"{horizon.rmse:5.1f}" for horizon in result.horizons)
    longest = result.horizons[-1]
    return (f"{name:<28} RMSE {'/'.join(str(h.minutes) for h in result.horizons)}: {rmse_values} | "
            f"meal-free {longest.minutes}: {longest.rmse_meal_free:5.1f} | "
            f"hypo P/R: {result.hypo_precision:.2f}/{result.hypo_recall:.2f} | "
            f"basal effect: {result.basal_effect_mgdl:+6.1f} mg/dL ({result.basal_effect_correct_sign:.0%} correct)")
