"""
Evaluates the persistence and linear baselines and saves them to results/. Needs numpy only.

    python DL/scripts/run_baselines.py
    python DL/scripts/run_baselines.py --static      linear model with the patient's steady-state basal
"""
import argparse

import _bootstrap  # noqa: F401

from DL.evaluation.metrics import format_result_line
from DL.training.baselines import run_baselines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--static", action="store_true")
    arguments = parser.parse_args()

    for result in run_baselines(arguments.static):
        result.save()
        print(format_result_line(result.name, result.val))
    print("\n(val numbers; look at test only for the final, chosen model)")


if __name__ == "__main__":
    main()
