"""Kiértékelés a bolus-PPO modellekhez.

A közös glucoframe.evaluate basal-policyt vár, ezért a bolusos MVP-hez külön
evaluator kell. Ugyanazt a SimSessiont és metric függvényeket használja.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from glucoframe.core.session import SimSession
from glucoframe.gym_env import GlucoEnv


def _action_to_bolus_units(
    action,
    max_bolus_units,
    action_power,
):
    a = float(
        np.clip(
            np.asarray(action).reshape(-1)[0],
            -1.0,
            1.0,
        )
    )

    normalized_action = (a + 1.0) / 2.0

    return (
        max_bolus_units
        * normalized_action ** action_power
    )



def run_bolus_episode(
    model,
    patient,
    seed,
    hours=72,
    safety=True,
    reward="tir",
    max_bolus_units=5.0,
    action_power=12.0,
    low_limit=54.0,
    high_limit=None,
    deterministic=True,
):
    """Egy hosszú bolus-PPO epizód futtatása.

    A low/high limitek csak a TESZTET állítják le; az agent observationjébe
    továbbra sem kerül true BG.
    """
    session = SimSession(
        patient,
        seed=seed,
        hours=hours,
        reward=reward,
        safety=safety,
        hybrid_bolus=False,
    )
    obs = session.reset()

    failure = None
    failure_bg = None

    while True:
        vec = GlucoEnv.to_vector(obs)
        action, _ = model.predict(
            vec,
            deterministic=deterministic,
        )

        raw_action = float(
            np.clip(
                np.asarray(action).reshape(-1)[0],
                -1.0,
                1.0,
            )
        )

        requested_bolus_units = _action_to_bolus_units(
            action,
            max_bolus_units,
            action_power,
        )

        # V3:
        # nincs meal gate és nincs 60 perces bolus budget.
        bolus_units = requested_bolus_units

        bolus_rate = bolus_units / session.env.sample_time

        obs, _, terminated, truncated, info = session.step(
            session.basal_ss,
            bolus=bolus_rate,
        )

        # Diagnosztikai adatok a log utolsó sorába.
        session.log[-1]["ppo_action"] = raw_action
        session.log[-1]["requested_bolus"] = requested_bolus_units
        session.log[-1]["bolus_units"] = bolus_units
        session.log[-1]["action_power"] = action_power

        bg = float(info["bg"])

        if low_limit is not None and bg <= low_limit:
            failure = "low"
            failure_bg = bg
            break

        if high_limit is not None and bg >= high_limit:
            failure = "high"
            failure_bg = bg
            break

        if terminated:
            failure = "simglucose_terminated"
            failure_bg = bg
            break

        if truncated:
            break

    hist = session.history()
    metrics = session.metrics()
    result = {
        "patient": patient,
        "seed": seed,
        "safety": safety,
        "requested_hours": hours,
        "steps": len(hist),
        "hours_completed": len(hist) * session.env.sample_time / 60.0,
        "completed": failure is None and len(hist) >= session.max_steps,
        "failure": failure or "",
        "failure_bg": failure_bg,
        "min_bg": float(hist["bg"].min()),
        "max_bg": float(hist["bg"].max()),
        **metrics,
    }
    return result, hist


def evaluate_bolus_model(
    model,
    patients,
    seeds,
    hours=72,
    safety=True,
    reward="tir",
    max_bolus_units=5.0,
    action_power=12.0,
    low_limit=54.0,
    high_limit=None,
    deterministic=True,
    failure_dir=None,
):
    rows = []
    failure_dir = Path(failure_dir) if failure_dir else None
    if failure_dir:
        failure_dir.mkdir(parents=True, exist_ok=True)

    for patient in patients:
        for seed in seeds:
            result, hist = run_bolus_episode(
                model=model,
                patient=patient,
                seed=seed,
                hours=hours,
                safety=safety,
                reward=reward,
                max_bolus_units=max_bolus_units,
                action_power=action_power,
                low_limit=low_limit,
                high_limit=high_limit,
                deterministic=deterministic,
            )
            rows.append(result)

            if failure_dir and result["failure"]:
                # A teljes log mellett külön az utolsó 2 órát is mentjük.
                stem = f"{patient.replace('#', '_')}_seed{seed}_{result['failure']}"
                hist.to_csv(failure_dir / f"{stem}_full.csv", index=False)
                steps_2h = int(120 / 3)
                hist.tail(steps_2h).to_csv(
                    failure_dir / f"{stem}_last2h.csv", index=False
                )

    return pd.DataFrame(rows)
