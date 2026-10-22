"""
Prints the comparison table of all runs and saves it to results/summary_<split>.md.

    python DL/scripts/compare_runs.py
    python DL/scripts/compare_runs.py --split test     ONLY at the end, for the chosen model
    python DL/scripts/compare_runs.py --filter gru     only runs whose name matches the regex
"""
import argparse

import _bootstrap  # noqa: F401

from DL.config import RESULTS_DIR
from DL.evaluation.comparison import build_comparison_table, load_all_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--filter", default="")
    arguments = parser.parse_args()

    results = load_all_results(arguments.filter)
    table = build_comparison_table(results, arguments.split)
    print(table)
    if results:
        summary_file = RESULTS_DIR / f"summary_{arguments.split}.md"
        summary_file.write_text(table, encoding="utf-8")
        print(f"\nSaved: {summary_file}")


if __name__ == "__main__":
    main()
