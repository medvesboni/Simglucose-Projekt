"""
Turns the raw days into training windows: data/processed/{train,val,test}.npz + meta.json.
Splits by day, normalizes with train statistics only. See data_pipeline/dataset.py for the window layout.

    python DL/scripts/prepare_data.py
    python DL/scripts/prepare_data.py --stride 1      one window per step (more, but highly correlated)
"""
import argparse
import json
import warnings
from pathlib import Path

import _bootstrap  # noqa: F401

from DL.config import FUTURE_FEATURES, HISTORY_STEPS, HORIZON_STEPS, PAST_FEATURES, PROCESSED_DIR, RAW_DIR
from DL.data_pipeline.loading import SPLIT_NAMES, assign_splits, load_days
from DL.data_pipeline.windowing import build_split, compute_normalization, normalize, stats_to_dict


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--history", type=int, default=HISTORY_STEPS)
    parser.add_argument("--horizon", type=int, default=HORIZON_STEPS)
    parser.add_argument("--stride", type=int, default=3, help="take a window every N steps")
    parser.add_argument("--target", choices=["bg", "cgm"], default="bg", help="bg: true BG, cgm: noisy sensor")
    parser.add_argument("--split-seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    warnings.filterwarnings("ignore")

    days = load_days(arguments.source)
    split_of_day = assign_splits(list(days["day_id"].unique()), seed=arguments.split_seed)
    days["split"] = days["day_id"].map(split_of_day)

    stats = compute_normalization(days[days["split"] == "train"])
    days_normalized = normalize(days, stats)

    arguments.output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split_name in SPLIT_NAMES:
        split_rows = days[days["split"] == split_name]
        split = build_split(split_rows, days_normalized, arguments.history, arguments.horizon,
                            arguments.stride, arguments.target)
        if split is None:
            print(f"  {split_name}: no windows")
            continue
        split.save(arguments.output / f"{split_name}.npz")
        counts[split_name] = {"windows": len(split), "days": split.day_count()}
        print(f"  {split_name}: {split.day_count()} days, {len(split):,} windows, "
              f"past {split.past.shape}, future {split.future.shape}, y {split.y.shape}")

    days_of_split = {name: sorted(d for d, s in split_of_day.items() if s == name) for name in SPLIT_NAMES}
    metadata = {
        "history": arguments.history,
        "horizon": arguments.horizon,
        "stride": arguments.stride,
        "target": arguments.target,
        "past_features": PAST_FEATURES,
        "future_features": FUTURE_FEATURES,
        "norm_stats": stats_to_dict(stats),
        "split_seed": arguments.split_seed,
        "counts": counts,
        "splits": days_of_split,
    }
    (arguments.output / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved: {arguments.output}")


if __name__ == "__main__":
    main()
