"""Közös kiértékelő: bármely policy(obs) -> basal függvény, ugyanazon a tesztkészleten.

python -m glucoframe.evaluate glucoframe.policies:steady --name baseline --out results/baseline.csv
"""
import argparse
import importlib
from pathlib import Path

import pandas as pd

from glucoframe.core.session import RESERVED_SEEDS, SimSession, run_episode

TEST_PATIENTS = [f"adult#{i:03d}" for i in range(1, 11)]
TEST_SEEDS = list(RESERVED_SEEDS)     # a tanításhoz SOHA ne használjátok ezeket


def load_policy(path):
    module, func = path.split(":")
    return getattr(importlib.import_module(module), func)


def evaluate(policy, name, patients=TEST_PATIENTS, seeds=TEST_SEEDS,
             hours=24, safety=True, decision_every=1, control="bolus"):
    rows = []
    for p in patients:
        for sd in seeds:
            s = SimSession(p, seed=sd, hours=hours, safety=safety, control=control)
            run_episode(s, policy, decision_every)   # pl. LLM: 10 = 30 percenként dönt
            rows.append({"controller": name, "patient": p, "seed": sd,
                         "safety": safety, "control": control, **s.metrics()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="modul:fuggveny, pl. glucoframe.policies:steady")
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--decision-every", type=int, default=1)
    ap.add_argument("--control", choices=["bolus", "basal"], default="bolus",
                    help="mit ad vissza a policy: bólus (U) vagy bázis (U/perc)")
    ap.add_argument("--out", default="results/result.csv")
    a = ap.parse_args()
    df = evaluate(load_policy(a.policy), a.name, safety=not a.no_safety,
                  decision_every=a.decision_every, control=a.control)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[["TIR", "TBR70", "TBR54", "TAR180", "CV", "RI"]].mean().round(2))


if __name__ == "__main__":
    main()
