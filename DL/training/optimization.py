"""
The training + optimization plan, run stage by stage. Each stage starts from the best settings of
the previous stage (results/best_settings.json) and changes one thing; every setting runs with 3 seeds.

  stage 0  smoke test    every model 1 epoch on 5% of the days, nothing saved (catches crashes early)
  stage 1  architecture  mlp, cnn, lstm, gru                                  -> picks the best model
  stage 2  loss / input  default, huber loss, hypo weighting, static input    -> picks the best variant
  stage 3  optimizer     adam, adamw, rmsprop, sgd                            -> picks the best optimizer
  stage 4  data amount   5-100% of the training days (learning curve)         -> no pick, answers "is the data enough?"

Each pick is saved as results/best_after_stage_<n>.json, and stage n+1 starts from that file, so the
stages always build on each other in order. results/best_settings.json is always the latest pick.

Selection rule (pick_best_group): lowest mean val RMSE at 180 min, but only among settings whose
basal effect has the correct (negative) sign in >= 90% of windows. A model that ignores basal is
useless for dosing, however accurate it is. best_settings.json can be edited by hand to override a pick.
Finished runs with identical settings are skipped, so any stage can be stopped and restarted.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from DL.config import MODEL_NAMES, RESULTS_DIR
from DL.evaluation.comparison import build_comparison_table, group_by_setting
from DL.evaluation.run_result import RunResult, result_matches
from DL.training.settings import OPTIMIZERS, TrainSettings

TrainFunction = Callable[[TrainSettings], RunResult]

SEEDS: tuple[int, ...] = (0, 1, 2)
SELECTION_HORIZON_MINUTES: int = 180
MIN_CORRECT_BASAL_SIGN: float = 0.9
LEARNING_CURVE_FRACTIONS: tuple[float, ...] = (0.05, 0.1, 0.3, 0.6, 1.0)
LATEST_BEST_FILE: Path = RESULTS_DIR / "best_settings.json"

STAGE_NAMES: dict[int, str] = {
    0: "smoke_test",
    1: "architecture",
    2: "loss_and_inputs",
    3: "optimizer",
    4: "learning_curve",
}
STAGES_WITH_PICK: tuple[int, ...] = (1, 2, 3)


@dataclass
class BestSettings:
    stage: int
    group_name: str
    best_run_name: str           # the seed with the lowest val RMSE: the model the policy will load
    val_rmse_180: float
    settings: TrainSettings      # seed-independent settings of the winning group

    def save(self, results_dir: Path = RESULTS_DIR) -> None:
        values = {
            "stage": self.stage,
            "group_name": self.group_name,
            "best_run_name": self.best_run_name,
            "val_rmse_180": self.val_rmse_180,
            "settings": self.settings.to_dict(),
        }
        text = json.dumps(values, indent=2)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / f"best_after_stage_{self.stage}.json").write_text(text, encoding="utf-8")
        (results_dir / LATEST_BEST_FILE.name).write_text(text, encoding="utf-8")

    @staticmethod
    def load_after_stage(stage: int, results_dir: Path = RESULTS_DIR) -> BestSettings | None:
        path = results_dir / f"best_after_stage_{stage}.json"
        if not path.exists():
            return None
        values = json.loads(path.read_text(encoding="utf-8"))
        return BestSettings(
            stage=values["stage"],
            group_name=values["group_name"],
            best_run_name=values["best_run_name"],
            val_rmse_180=values["val_rmse_180"],
            settings=TrainSettings(**values["settings"]),
        )


def with_seeds(variants: list[TrainSettings]) -> list[TrainSettings]:
    runs = []
    for variant in variants:
        for seed in SEEDS:
            runs.append(replace(variant, seed=seed, name=""))
    return runs


def smoke_test_runs() -> list[TrainSettings]:
    return [TrainSettings(model=model, epochs=1, train_fraction=0.05) for model in MODEL_NAMES]


def stage_variants(stage: int, base: TrainSettings | None, epochs: int) -> list[TrainSettings]:
    """The settings tried in one stage (without seeds). Stages 2-4 need the previous best as base."""
    if stage == 1:
        return [TrainSettings(model=model, epochs=epochs) for model in MODEL_NAMES]
    if base is None:
        raise ValueError(f"Stage {stage} needs stage {stage - 1} first (results/best_after_stage_{stage - 1}.json)")
    base = replace(base, epochs=epochs, seed=0, name="")
    if stage == 2:
        default = replace(base, loss="mse", hypo_weight=0.0, use_static=False)
        return [
            default,
            replace(default, loss="huber"),
            replace(default, hypo_weight=3.0),
            replace(default, use_static=True),
        ]
    if stage == 3:
        return [replace(base, optimizer=optimizer) for optimizer in OPTIMIZERS]
    if stage == 4:
        return [replace(base, train_fraction=fraction) for fraction in LEARNING_CURVE_FRACTIONS]
    raise ValueError(f"Unknown stage: {stage}")


def pending_runs(runs: list[TrainSettings]) -> list[TrainSettings]:
    return [run for run in runs if not result_matches(run.run_name(), run.to_dict())]


def load_results(runs: list[TrainSettings], results_dir: Path = RESULTS_DIR) -> list[RunResult]:
    results = []
    for run in runs:
        path = results_dir / f"{run.run_name()}.json"
        if path.exists():
            results.append(RunResult.load(path))
    return results


def group_score(runs: list[RunResult]) -> tuple[float, float]:
    """(mean val RMSE at the selection horizon, mean share of windows with correct basal sign)."""
    rmse_values = [run.val.at(SELECTION_HORIZON_MINUTES).rmse for run in runs]
    correct_sign_values = [run.val.basal_effect_correct_sign for run in runs]
    return float(np.mean(rmse_values)), float(np.mean(correct_sign_values))


def pick_best_group(results: list[RunResult]) -> tuple[str, list[RunResult]]:
    best_name = ""
    best_runs: list[RunResult] = []
    best_rmse = float("inf")
    for group_name, runs in group_by_setting(results).items():
        rmse, correct_sign = group_score(runs)
        if correct_sign < MIN_CORRECT_BASAL_SIGN:
            print(f"  {group_name}: excluded, basal effect has the correct sign in only {correct_sign:.0%} of windows")
            continue
        if rmse < best_rmse:
            best_name, best_runs, best_rmse = group_name, runs, rmse
    if not best_runs:
        raise RuntimeError("No setting has a usable basal effect; check the data / model before going on")
    return best_name, best_runs


def settings_of_group(run: RunResult) -> TrainSettings:
    values = dict(run.settings)
    values.pop("backend", None)
    values["seed"] = 0
    values["name"] = ""
    return TrainSettings(**values)


def make_best_settings(stage: int, results: list[RunResult]) -> BestSettings:
    group_name, runs = pick_best_group(results)
    best_run = min(runs, key=lambda run: run.val.at(SELECTION_HORIZON_MINUTES).rmse)
    rmse, _ = group_score(runs)
    return BestSettings(
        stage=stage,
        group_name=group_name,
        best_run_name=best_run.name,
        val_rmse_180=rmse,
        settings=settings_of_group(best_run),
    )


def run_smoke_test(train: Callable[[TrainSettings, bool], RunResult]) -> None:
    for settings in smoke_test_runs():
        print(f"\n=== smoke test: {settings.model}")
        try:
            train(settings, False)
        except Exception as error:
            raise RuntimeError(f"Smoke test failed for model '{settings.model}': {error}") from error
    print("\nSmoke test passed: every model builds, trains and evaluates.")


def run_stage(stage: int, epochs: int, train: TrainFunction) -> BestSettings | None:
    previous_best = BestSettings.load_after_stage(stage - 1)
    base = None
    if previous_best is not None:
        base = previous_best.settings
    runs = with_seeds(stage_variants(stage, base, epochs))
    todo = pending_runs(runs)
    print(f"\n##### Stage {stage} ({STAGE_NAMES[stage]}): {len(runs)} runs, {len(todo)} still to do")

    finished_seconds: list[float] = []
    for index, settings in enumerate(todo, start=1):
        remaining_text = ""
        if finished_seconds:
            remaining_minutes = np.mean(finished_seconds) * (len(todo) - index + 1) / 60
            remaining_text = f", about {remaining_minutes:.0f} min left in this stage"
        print(f"\n=== [{index}/{len(todo)}] {settings.run_name()}{remaining_text}")
        result = train(settings)
        finished_seconds.append(result.train_seconds)

    results = load_results(runs)
    table = build_comparison_table(results, "val")
    print("\n" + table)
    (RESULTS_DIR / f"stage_{stage}_{STAGE_NAMES[stage]}.md").write_text(table, encoding="utf-8")

    if stage not in STAGES_WITH_PICK:
        return None
    best = make_best_settings(stage, results)
    best.save()
    print(f"\nBest after stage {stage}: {best.group_name} (val RMSE {SELECTION_HORIZON_MINUTES} min: "
          f"{best.val_rmse_180:.1f} mg/dL), best single model: {best.best_run_name}")
    return best
