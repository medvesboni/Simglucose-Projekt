"""Checks the metrics on predictors with a known answer."""
import numpy as np

from DL.data_pipeline.dataset import SplitData, make_model_inputs, make_targets
from DL.evaluation.metrics import EvaluationResult, evaluate_predictor

HORIZON = 60


def make_split(window_count: int = 50) -> SplitData:
    rng = np.random.default_rng(0)
    y = rng.uniform(60, 250, size=(window_count, HORIZON)).astype(np.float32)
    return SplitData(
        past=rng.normal(size=(window_count, 20, 6)).astype(np.float32),
        future=np.ones((window_count, HORIZON, 1), np.float32),
        y=y,
        cgm_now=rng.uniform(80, 200, size=window_count).astype(np.float32),
        future_cho=np.where(np.arange(window_count) % 2 == 0, 0.0, 40.0).astype(np.float32),
        step=np.arange(window_count, dtype=np.int16),
        patient=np.array(["adult#001"] * window_count),
        seed=np.full(window_count, 1000, dtype=np.int32),
        safety_on=np.zeros(window_count, bool),
        basal_ss=np.full(window_count, 0.02, np.float32),
    )


def test_perfect_predictor_has_zero_error():
    split = make_split()
    targets = make_targets(split)
    result = evaluate_predictor(lambda inputs: targets, make_model_inputs(split, False), split)
    for horizon in result.horizons:
        assert horizon.rmse < 1e-3
    assert result.hypo_recall == 1.0 or result.hypo_rate == 0.0


def test_basal_effect_sign_follows_the_model():
    split = make_split()
    inputs = make_model_inputs(split, False)

    def more_insulin_lowers_bg(model_inputs):
        planned_basal = model_inputs["future"][:, :, 0]
        return -np.cumsum(planned_basal, axis=1) / 100

    result = evaluate_predictor(more_insulin_lowers_bg, inputs, split)
    assert result.basal_effect_mgdl < 0
    assert result.basal_effect_correct_sign == 1.0


def test_result_survives_dict_round_trip():
    split = make_split()
    result = evaluate_predictor(lambda inputs: make_targets(split), make_model_inputs(split, False), split)
    assert EvaluationResult.from_dict(result.to_dict()) == result
