"""
Generates training days on the simulator, in parallel, resumable (Ctrl+C keeps the finished days).
Output: data/raw/<patient>_<seed>.csv.gz. Next step: analyze_data.py, then prepare_data.py.

    python DL/scripts/generate_data.py --days 3        quick test (30 days)
    python DL/scripts/generate_data.py                 10 adults x 100 days
"""
import argparse
import os
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from DL.config import RAW_DIR
from DL.data_pipeline.generation import build_day_tasks, run_day_tasks

DEFAULT_PATIENTS = [f"adult#{number:03d}" for number in range(1, 11)]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patients", nargs="+", default=DEFAULT_PATIENTS)
    parser.add_argument("--days", type=int, default=100, help="days per patient")
    parser.add_argument("--start-seed", type=int, default=1000, help="0-99: RL default pool, 100-102: test set")
    parser.add_argument("--safety-fraction", type=float, default=0.5, help="share of days with the safety layer on")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output", type=Path, default=RAW_DIR)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    arguments.output.mkdir(parents=True, exist_ok=True)
    tasks = build_day_tasks(arguments.patients, arguments.days, arguments.start_seed,
                            arguments.safety_fraction, arguments.hours, arguments.output)
    print(f"{len(tasks)} days on {arguments.workers} workers -> {arguments.output}")

    start_time = time.time()
    finished_count = 0
    new_count = 0
    try:
        for result in run_day_tasks(tasks, arguments.workers):
            finished_count += 1
            if not result.skipped:
                new_count += 1
            if finished_count % 10 == 0 or finished_count == len(tasks):
                elapsed_minutes = (time.time() - start_time) / 60
                remaining_minutes = 0.0
                if new_count > 0:
                    remaining_minutes = elapsed_minutes / new_count * (len(tasks) - finished_count)
                print(f"  {finished_count}/{len(tasks)} done ({new_count} new), "
                      f"{elapsed_minutes:.1f} min elapsed, ~{remaining_minutes:.1f} min left", flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Finished days are kept; run again to continue.")
        return
    print(f"Done: {new_count} new days, {finished_count - new_count} already existed.")


if __name__ == "__main__":  # required on Windows for multiprocessing
    main()
