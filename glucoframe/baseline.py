"""Basal-bolus baseline futtatása + tanítóadat a neurális hálónak.

python -m glucoframe.baseline --patients adult#001 adult#002 --seeds 0 1 2 --out data/baseline.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from glucoframe.core.session import BASAL_RANGE, CONTROLS, RESERVED_SEEDS, SimSession, run_episode
from glucoframe.policies import meal_bolus, steady

EXPLORE_EVERY = 10   # felfedezésnél 30 percenként új, véletlen szorzó


def explore_policy(seed, control="bolus"):
    """Véletlen adagolás a tanítóadathoz, seedelve; a szorzó 30 percenként új, [1/3, 3] között.

    control="bolus": a standard étkezési bólus × szorzó (alul- és túladagolt étkezések).
    control="basal": nyugalmi bázis × szorzó.
    """
    rng = np.random.default_rng(seed)
    state = {"step": 0, "mult": 1.0}

    def policy(obs):
        if state["step"] % EXPLORE_EVERY == 0:
            state["mult"] = BASAL_RANGE ** rng.uniform(-1, 1)
        state["step"] += 1
        base = meal_bolus(obs) if obs["control"] == "bolus" else obs["basal_ss"]
        return base * state["mult"]
    return policy


def run(patient, seed, hours=24, explore=False, control="bolus"):
    s = SimSession(patient, seed=seed, hours=hours, safety=not explore, control=control)
    # minden lépésben hívjuk: bólusnál a tartás 0-t jelentene a döntések között
    run_episode(s, explore_policy(seed, control) if explore else steady)
    name = "explore" if explore else "basal_bolus"
    log = s.history().assign(patient=patient, seed=seed, controller=name)
    return log, {"patient": patient, "seed": seed, **s.metrics()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="+", default=[f"adult#{i:03d}" for i in range(1, 11)])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--explore", action="store_true", help="véletlen adagolás a tanítóadathoz")
    ap.add_argument("--control", choices=CONTROLS, default="bolus",
                    help="explore módban mit változtat véletlenül: a bólust vagy a bázist")
    ap.add_argument("--out", default="data/baseline.csv")
    a = ap.parse_args()
    if set(a.seeds) & set(RESERVED_SEEDS):
        ap.error(f"A {RESERVED_SEEDS} seedek a tesztkészletnek vannak fenntartva (evaluate.py)")
    logs, rows = [], []
    for p in a.patients:
        for sd in a.seeds:
            log, m = run(p, sd, a.hours, a.explore, a.control)
            logs.append(log)
            rows.append(m)
            print(p, sd, f"TIR={m['TIR']:.1f}% TBR70={m['TBR70']:.1f}%")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(logs).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out.with_name(out.stem + "_metrics.csv"), index=False)


if __name__ == "__main__":
    main()
