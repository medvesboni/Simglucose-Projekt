import argparse

import numpy as np
from stable_baselines3 import PPO

from glucoframe.core.session import SimSession
from glucoframe.gym_env import GlucoEnv


def meal_in_recent_window(session, meal_window_min):
    steps = max(
        1,
        int(np.ceil(
            meal_window_min / session.env.sample_time
        ))
    )

    recent_rows = session.log[-steps:]

    return any(
        float(row.get("cho", 0.0)) > 0.0
        for row in recent_rows
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", required=True)
    ap.add_argument("--patient", default="adult#001")
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--hours", type=float, default=72.0)
    ap.add_argument("--max-bolus", type=float, default=5.0)
    ap.add_argument("--meal-window-min", type=float, default=60.0)

    a = ap.parse_args()

    model = PPO.load(a.model)

    session = SimSession(
        patient=a.patient,
        seed=a.seed,
        hours=a.hours,
        reward="tir",
        safety=True,
        hybrid_bolus=False,
    )

    obs = session.reset()

    actions = []
    requested_boluses = []
    actual_boluses = []
    meal_windows = []

    done = False

    while not done:
        vec = GlucoEnv.to_vector(obs)

        action, _ = model.predict(
            vec,
            deterministic=True,
        )

        raw_action = float(
            np.clip(
                np.asarray(action).reshape(-1)[0],
                -1.0,
                1.0,
            )
        )

        requested_bolus = (
            (raw_action + 1.0)
            * 0.5
            * a.max_bolus
        )

        meal_window_active = meal_in_recent_window(
            session,
            a.meal_window_min,
        )

        steps_in_window = max(
            1,
            int(np.ceil(
                a.meal_window_min / session.env.sample_time
            ))
        )

        recent_rows = session.log[-steps_in_window:]

        recent_bolus = sum(
            float(row.get("bolus", 0.0))
            for row in recent_rows
        )

        remaining_bolus = max(
            0.0,
            a.max_bolus - recent_bolus,
        )

        if meal_window_active:
            actual_bolus = min(
                requested_bolus,
                remaining_bolus,
            )
        else:
            actual_bolus = 0.0

        bolus_rate = (
            actual_bolus
            / session.env.sample_time
        )

        obs, reward, terminated, truncated, info = session.step(
            session.basal_ss,
            bolus=bolus_rate,
        )

        actions.append(raw_action)
        requested_boluses.append(requested_bolus)
        actual_boluses.append(actual_bolus)
        meal_windows.append(meal_window_active)

        done = terminated or truncated

    actions = np.asarray(actions)
    requested_boluses = np.asarray(requested_boluses)
    actual_boluses = np.asarray(actual_boluses)
    meal_windows = np.asarray(meal_windows)

    positive_actions = actions > 0.0
    actual_bolus_steps = actual_boluses > 0.0

    print()
    print("=== PPO BOLUS DIAGNOSTIKA ===")
    print(f"Model: {a.model}")
    print(f"Patient: {a.patient}")
    print(f"Seed: {a.seed}")
    print(f"Steps: {len(actions)}")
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
    print("MEAL WINDOW:")
    print(
        f"  active: "
        f"{meal_windows.sum()} / {len(meal_windows)} "
        f"({meal_windows.mean() * 100:.2f}%)"
    )

    print()
    print("BOLUS:")
    print(
        f"  requested total: "
        f"{requested_boluses.sum():.2f} U"
    )
    print(
        f"  actual total:    "
        f"{actual_boluses.sum():.2f} U"
    )
    print(
        f"  actual bolus steps: "
        f"{actual_bolus_steps.sum()}"
    )

    if actual_bolus_steps.any():
        print(
            f"  mean actual bolus: "
            f"{actual_boluses[actual_bolus_steps].mean():.3f} U"
        )
        print(
            f"  max actual bolus: "
            f"{actual_boluses.max():.3f} U"
        )

    log = session.history()

    print()
    print("GLUCOSE:")
    print(f"  min BG: {log['bg'].min():.2f}")
    print(f"  max BG: {log['bg'].max():.2f}")
    print(f"  final BG: {log['bg'].iloc[-1]:.2f}")


if __name__ == "__main__":
    main()