import argparse

import numpy as np
from stable_baselines3 import PPO

from glucoframe.core.session import SimSession
from glucoframe.gym_env import GlucoEnv


def action_to_bolus(
    action,
    max_bolus,
    action_power,
):
    raw_action = float(
        np.clip(
            np.asarray(action).reshape(-1)[0],
            -1.0,
            1.0,
        )
    )

    normalized_action = (raw_action + 1.0) / 2.0

    bolus_units = (
        max_bolus
        * normalized_action ** action_power
    )

    return raw_action, bolus_units


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", required=True)
    ap.add_argument("--patient", default="adult#001")
    ap.add_argument("--seed", type=int, default=200)

    ap.add_argument(
        "--hours",
        type=float,
        default=168.0,
    )

    ap.add_argument(
        "--max-bolus",
        type=float,
        default=5.0,
    )

    ap.add_argument(
        "--action-power",
        type=float,
        default=12.0,
    )

    a = ap.parse_args()

    model = PPO.load(a.model)

    session = SimSession(
        a.patient,
        seed=a.seed,
        hours=a.hours,
        reward="tir",
        safety=True,
        hybrid_bolus=False,
    )

    obs = session.reset()

    actions = []
    boluses = []

    while True:
        vec = GlucoEnv.to_vector(obs)

        action, _ = model.predict(
            vec,
            deterministic=True,
        )

        raw_action, bolus_units = action_to_bolus(
            action,
            a.max_bolus,
            a.action_power,
        )

        bolus_rate = (
            bolus_units
            / session.env.sample_time
        )

        obs, _, terminated, truncated, info = session.step(
            session.basal_ss,
            bolus=bolus_rate,
        )

        actions.append(raw_action)
        boluses.append(bolus_units)

        if terminated or truncated:
            break

    actions = np.asarray(actions)
    boluses = np.asarray(boluses)

    positive_actions = actions > 0.0
    meaningful_boluses = boluses > 0.001

    print()
    print("=== PPO BOLUS DIAGNOSTIKA V3 ===")
    print(f"Model: {a.model}")
    print(f"Patient: {a.patient}")
    print(f"Seed: {a.seed}")
    print(f"Hours: {a.hours:g}")
    print(f"Steps: {len(actions)}")
    print(f"Action power: {a.action_power:g}")

    print()
    print("ACTION:")
    print(f"  mean: {actions.mean():.6f}")
    print(f"  min:  {actions.min():.6f}")
    print(f"  max:  {actions.max():.6f}")
    print(
        f"  positive: "
        f"{positive_actions.sum()} / {len(actions)} "
        f"({positive_actions.mean() * 100:.2f}%)"
    )

    print()
    print("BOLUS:")
    print(f"  total: {boluses.sum():.2f} U")
    print(
        f"  per day: "
        f"{boluses.sum() / (a.hours / 24.0):.2f} U/day"
    )
    print(
        f"  mean / step: "
        f"{boluses.mean():.6f} U"
    )
    print(f"  max: {boluses.max():.3f} U")
    print(
        f"  >0.001 U steps: "
        f"{meaningful_boluses.sum()} / {len(boluses)}"
    )

    hist = session.history()

    print()
    print("GLUCOSE:")
    print(f"  min BG: {hist['bg'].min():.2f}")
    print(f"  max BG: {hist['bg'].max():.2f}")
    print(f"  final BG: {hist['bg'].iloc[-1]:.2f}")


if __name__ == "__main__":
    main()