"""
Baselines every neural network has to beat. Only numpy is needed.

  persistence: future BG = current CGM (model output 0). Ignores basal completely.
  linear:      ridge regression on all flattened inputs, solved in closed form.
               If a network cannot beat this, its complexity adds nothing.
run_baselines() evaluates both on val and test and returns their RunResults.
"""
from __future__ import annotations

import numpy as np

from DL.data_pipeline.dataset import ModelInputs, SplitData, flatten_inputs, load_split, make_model_inputs, make_targets
from DL.evaluation.metrics import evaluate_predictor
from DL.evaluation.run_result import RunResult

RIDGE_PENALTY: float = 1.0


class RidgeRegression:
    def __init__(self, penalty: float = RIDGE_PENALTY) -> None:
        self.penalty = penalty
        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None
        self.weights: np.ndarray | None = None

    def fit(self, features: np.ndarray, targets: np.ndarray) -> RidgeRegression:
        self.feature_mean = features.mean(axis=0)
        self.feature_std = features.std(axis=0) + 1e-6
        design = self.design_matrix(features)
        regularization = self.penalty * np.eye(design.shape[1])
        self.weights = np.linalg.solve(design.T @ design + regularization, design.T @ targets)
        return self

    def design_matrix(self, features: np.ndarray) -> np.ndarray:
        standardized = (features - self.feature_mean) / self.feature_std
        bias_column = np.ones((len(features), 1))
        return np.hstack([standardized, bias_column])

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.design_matrix(features) @ self.weights


def persistence_predict(inputs: ModelInputs) -> np.ndarray:
    window_count = len(inputs["future"])
    horizon = inputs["future"].shape[1]
    return np.zeros((window_count, horizon), dtype=np.float32)


def run_baselines(use_static: bool) -> list[RunResult]:
    train: SplitData = load_split("train")
    val: SplitData = load_split("val")
    test: SplitData = load_split("test")
    train_inputs = make_model_inputs(train, use_static)
    val_inputs = make_model_inputs(val, use_static)
    test_inputs = make_model_inputs(test, use_static)

    persistence = RunResult(
        name="persistence",
        model="persistence",
        seed=0,
        val=evaluate_predictor(persistence_predict, val_inputs, val),
        test=evaluate_predictor(persistence_predict, test_inputs, test),
    )

    ridge = RidgeRegression().fit(flatten_inputs(train_inputs), make_targets(train))

    def ridge_predict(inputs: ModelInputs) -> np.ndarray:
        return ridge.predict(flatten_inputs(inputs))

    linear = RunResult(
        name="linear_static" if use_static else "linear",
        model="linear",
        seed=0,
        val=evaluate_predictor(ridge_predict, val_inputs, val),
        test=evaluate_predictor(ridge_predict, test_inputs, test),
        train_days=train.day_count(),
        settings={"use_static": use_static, "penalty": RIDGE_PENALTY},
    )
    return [persistence, linear]
