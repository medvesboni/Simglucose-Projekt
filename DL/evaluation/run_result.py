"""
RunResult: the outcome of one run (a baseline or one trained model with one seed), stored as
results/<name>.json. Written by training/, read by evaluation/comparison.py and training/optimization.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from DL.config import RESULTS_DIR
from DL.evaluation.metrics import EvaluationResult


@dataclass
class RunResult:
    name: str
    model: str
    seed: int
    val: EvaluationResult
    test: EvaluationResult
    parameter_count: int = 0
    train_days: int = 0
    epochs_run: int = 0
    train_seconds: float = 0.0
    settings: dict = field(default_factory=dict)

    def group_name(self) -> str:
        """The run name without the seed suffix: runs that differ only in seed share a group."""
        suffix = f"_s{self.seed}"
        if self.name.endswith(suffix):
            return self.name[: -len(suffix)]
        return self.name

    def save(self, results_dir: Path = RESULTS_DIR) -> Path:
        results_dir.mkdir(parents=True, exist_ok=True)
        values = {
            "name": self.name,
            "model": self.model,
            "seed": self.seed,
            "parameter_count": self.parameter_count,
            "train_days": self.train_days,
            "epochs_run": self.epochs_run,
            "train_seconds": self.train_seconds,
            "settings": self.settings,
            "val": self.val.to_dict(),
            "test": self.test.to_dict(),
        }
        path = results_dir / f"{self.name}.json"
        path.write_text(json.dumps(values, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def load(path: Path) -> RunResult:
        values = json.loads(path.read_text(encoding="utf-8"))
        return RunResult(
            name=values["name"],
            model=values["model"],
            seed=values["seed"],
            val=EvaluationResult.from_dict(values["val"]),
            test=EvaluationResult.from_dict(values["test"]),
            parameter_count=values.get("parameter_count", 0),
            train_days=values.get("train_days", 0),
            epochs_run=values.get("epochs_run", 0),
            train_seconds=values.get("train_seconds", 0.0),
            settings=values.get("settings", {}),
        )


def result_exists(name: str, results_dir: Path = RESULTS_DIR) -> bool:
    return (results_dir / f"{name}.json").exists()


def result_matches(name: str, settings: dict, results_dir: Path = RESULTS_DIR) -> bool:
    """True if a result with this name exists AND was trained with exactly these settings.
    A quick test run (e.g. 2 epochs) under the same name therefore does not count as done."""
    if not result_exists(name, results_dir):
        return False
    stored_settings = dict(RunResult.load(results_dir / f"{name}.json").settings)
    stored_settings.pop("backend", None)
    return stored_settings == settings
