"""
Builds the comparison table of all runs in results/: runs that differ only in their seed are
grouped and shown as mean ± std. If two settings differ by less than the std, the difference is noise.
Used by scripts/compare_runs.py.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from DL.config import RESULTS_DIR
from DL.evaluation.metrics import EvaluationResult
from DL.evaluation.run_result import RunResult


def load_all_results(name_filter: str = "", results_dir: Path = RESULTS_DIR) -> list[RunResult]:
    results: list[RunResult] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name.startswith("best_"):  # selection files of training/optimization.py, not runs
            continue
        result = RunResult.load(path)
        if name_filter and not re.search(name_filter, result.name):
            continue
        results.append(result)
    return results


def group_by_setting(results: list[RunResult]) -> dict[str, list[RunResult]]:
    groups: dict[str, list[RunResult]] = {}
    for result in results:
        groups.setdefault(result.group_name(), []).append(result)
    return groups


def mean_and_std(values: list[float], decimals: int = 1, signed: bool = False) -> str:
    sign = "+" if signed else ""
    text = f"{np.mean(values):{sign}.{decimals}f}"
    if len(values) > 1:
        text += f" ± {np.std(values):.{decimals}f}"
    return text


def table_row(group_name: str, runs: list[RunResult], split_name: str) -> tuple[float, str]:
    evaluations: list[EvaluationResult] = [getattr(run, split_name) for run in runs]
    cells = [group_name, str(len(runs))]
    for horizon in evaluations[0].horizons:
        cells.append(mean_and_std([e.at(horizon.minutes).rmse for e in evaluations]))
    longest = evaluations[0].horizons[-1].minutes
    cells.append(mean_and_std([e.at(longest).rmse_meal_free for e in evaluations]))
    cells.append(mean_and_std([e.hypo_recall for e in evaluations], decimals=2))
    cells.append(mean_and_std([e.basal_effect_mgdl for e in evaluations], signed=True))
    cells.append(f"{runs[0].parameter_count:,}")
    cells.append(str(runs[0].train_days))

    sort_key = float(np.mean([e.at(longest).rmse for e in evaluations]))
    return sort_key, "| " + " | ".join(cells) + " |"


def build_comparison_table(results: list[RunResult], split_name: str) -> str:
    if len(results) == 0:
        return f"No results in {RESULTS_DIR}"

    horizons = [horizon.minutes for horizon in getattr(results[0], split_name).horizons]
    headers = ["run", "n"] + [f"{m} min" for m in horizons]
    headers += [f"{horizons[-1]} min meal-free", "hypo recall", "basal effect", "params", "train days"]

    rows = []
    for group_name, runs in group_by_setting(results).items():
        rows.append(table_row(group_name, runs, split_name))
    rows.sort(key=lambda row: row[0])

    lines = [
        f"## Results ({split_name}, RMSE in mg/dL, n = number of seeds)",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    lines += [row_text for _, row_text in rows]
    return "\n".join(lines)
