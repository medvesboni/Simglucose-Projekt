"""Mentett bolus-PPO hosszú, diagnosztikai kiértékelése.

Példa:
python rl/evaluate_bolus.py --model models/ppo_bolus_100k --patient adult#001 \
    --seeds 200 201 202 --hours 72 --low-limit 54
"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO

from bolus_eval import evaluate_bolus_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--patient", default="adult#001")
    ap.add_argument("--reward", default="bump", choices=["tir", "risk_diff", "bump"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[200, 201, 202])
    ap.add_argument("--hours", type=float, default=168.0)
    ap.add_argument("--max-bolus", type=float, default=5.0)
    ap.add_argument(
        "--action-power",
        type=float,
        default=10.0,
    )
    ap.add_argument("--low-limit", type=float, default=54.0)
    ap.add_argument("--high-limit", type=float, default=None)
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--out", default="results/bolus_long.csv", help="Validation CSV kimeneti fajl neve")
    ap.add_argument("--failure-dir", default="results/bolus_failures")
    a = ap.parse_args()


    model = PPO.load(a.model)
    df = evaluate_bolus_model(
        model,
        patients=[a.patient],
        seeds=a.seeds,
        hours=a.hours,
        safety=not a.no_safety,
        reward=a.reward,
        max_bolus_units=a.max_bolus,
        action_power=a.action_power,
        low_limit=a.low_limit,
        high_limit=a.high_limit,
        failure_dir=a.failure_dir,
    )

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(df[["seed", "completed", "failure", "failure_bg",
              "hours_completed", "TIR", "TBR70", "TBR54",
              "TAR180", "CV", "RI", "min_bg", "max_bg"]].to_string(index=False))
    print("\nÁtlag:")
    print(df[["TIR", "TBR70", "TBR54", "TAR180", "CV", "RI",
              "min_bg", "max_bg", "hours_completed"]].mean(numeric_only=True).round(2))
    print(f"\nMentve: {a.out}")


if __name__ == "__main__":
    main()
