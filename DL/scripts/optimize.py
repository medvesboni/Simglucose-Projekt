"""
Trains and optimizes the models stage by stage (see training/optimization.py for the plan).
Resumable: stop it any time (Ctrl+C), run the same command again and it continues.
Every stage writes results/stage_<n>_<name>.md; the latest pick is in results/best_settings.json.

    python DL/scripts/optimize.py                       all stages: smoke test, then 1 -> 4
    python DL/scripts/optimize.py --stages 0 1          only the smoke test and the architecture stage
    python DL/scripts/optimize.py --stages 2            continue with stage 2 later
    python DL/scripts/optimize.py --dry-run             list what would run, train nothing
"""
import argparse

import _bootstrap  # noqa: F401

from DL.training.optimization import (STAGE_NAMES, BestSettings, pending_runs, run_smoke_test, run_stage,
                                      stage_variants, with_seeds)


def print_plan(stages: list[int], epochs: int) -> None:
    for stage in stages:
        if stage == 0:
            print("Stage 0 (smoke_test): every model 1 epoch on 5% of the days")
            continue
        previous_best = BestSettings.load_after_stage(stage - 1)
        base = None
        if previous_best is not None:
            base = previous_best.settings
        try:
            runs = with_seeds(stage_variants(stage, base, epochs))
        except ValueError as error:
            print(f"Stage {stage} ({STAGE_NAMES[stage]}): {error}")
            continue
        todo = pending_runs(runs)
        print(f"Stage {stage} ({STAGE_NAMES[stage]}): {len(runs)} runs, {len(todo)} still to do")
        for settings in todo:
            print(f"  {settings.run_name()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", type=int, nargs="+", choices=list(STAGE_NAMES), default=list(STAGE_NAMES))
    parser.add_argument("--epochs", type=int, default=100, help="max epochs per run (early stopping ends most runs sooner)")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    stages = sorted(arguments.stages)

    if arguments.dry_run:
        print_plan(stages, arguments.epochs)
        return

    try:
        from DL.training.trainer import train_model
    except ImportError as error:
        raise SystemExit(f"Deep learning libraries missing ({error}). Install: pip install keras torch") from error

    try:
        for stage in stages:
            if stage == 0:
                run_smoke_test(train_model)
            else:
                run_stage(stage, arguments.epochs, train_model)
    except KeyboardInterrupt:
        print("\nStopped. Finished runs are kept; run the same command again to continue.")
        return
    print("\nDone. Full table: python DL/scripts/compare_runs.py")


if __name__ == "__main__":
    main()
