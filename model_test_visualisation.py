"""Bolus-PPO vizualizáció custom mealekkel."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from stable_baselines3 import (
    PPO,
)

from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize,
)

from glucoframe.generate_meals import (
    generate_meals,
)

from rl.bolus_env import (
    BolusGlucoEnv,
)


ap = argparse.ArgumentParser()

ap.add_argument(
    "--days",
    type=int,
    default=7,
)

ap.add_argument(
    "--patient",
    default="adult#001",
)

ap.add_argument(
    "--model",
    required=True,
)

ap.add_argument(
    "--vecnormalize",
    default=None,
)

ap.add_argument(
    "--seed",
    type=int,
    default=200,
)

ap.add_argument(
    "--reward",
    default="bump",
)

ap.add_argument(
    "--max-bolus",
    type=float,
    default=5.0,
)

ap.add_argument(
    "--action-power",
    type=float,
    default=10.0,
)

a = ap.parse_args()


model = PPO.load(
    a.model
)


# ---------------------------------------------------------
# VecNormalize
# ---------------------------------------------------------

vec_path = None

if a.vecnormalize:
    vec_path = Path(
        a.vecnormalize
    )

else:
    model_path = str(
        a.model
    )

    if model_path.endswith(
        ".zip"
    ):
        model_path = (
            model_path[:-4]
        )

    candidate = Path(
        f"{model_path}"
        "_vecnormalize.pkl"
    )

    if candidate.exists():
        vec_path = candidate


vecnorm = None

if vec_path is not None:
    dummy = DummyVecEnv(
        [
            lambda:
            BolusGlucoEnv(
                patient=a.patient,
                hours=1,
                seed_pool=[0],
                reward=a.reward,

                max_bolus_units=(
                    a.max_bolus
                ),

                action_power=(
                    a.action_power
                ),

                meal_generator=(
                    generate_meals
                ),
            )
        ]
    )

    vecnorm = VecNormalize.load(
        str(vec_path),
        dummy,
    )

    vecnorm.training = False
    vecnorm.norm_reward = False

    print(
        f"VecNormalize: {vec_path}"
    )


# ---------------------------------------------------------
# Bolus environment
# ---------------------------------------------------------

env = BolusGlucoEnv(
    patient=a.patient,

    hours=(
        24 * a.days
    ),

    meal_generator=(
        generate_meals
    ),

    seed_pool=[
        a.seed
    ],

    reward=a.reward,

    max_bolus_units=(
        a.max_bolus
    ),

    action_power=(
        a.action_power
    ),
)


times = []
bgs = []
carbs = []

basal_units = []
bolus_units = []
total_insulin = []


observation, reset_info = (
    env.reset(
        seed=a.seed
    )
)


planned = (
    reset_info["meals"]
)


print(
    f"{a.patient}, "
    f"{a.days} nap, "
    f"{len(planned)} etkezes, "
    f"{sum(g for _, g in planned):.0f} g CH"
)


for t, grams in planned:
    minute = int(
        round(t * 60)
    )

    print(
        f"  "
        f"{minute // 1440 + 1}. nap "
        f"{minute % 1440 // 60:02d}:"
        f"{minute % 60:02d} "
        f"{grams:.0f} g"
    )


done = False


while not done:
    model_observation = (
        observation
    )

    if vecnorm is not None:
        model_observation = (
            vecnorm.normalize_obs(
                observation
            )
        )

    action, _ = (
        model.predict(
            model_observation,
            deterministic=True,
        )
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(
        action
    )

    done = (
        terminated
        or truncated
    )

    row = (
        env.session.log[-1]
    )

    times.append(
        pd.Timestamp(
            row["time"]
        )
    )

    bgs.append(
        row["cgm"]
    )

    carbs.append(
        row["cho"]
    )

    basal = (
        row["basal"]
        * env.session.env.sample_time
    )

    bolus = (
        row["bolus"]
    )

    basal_units.append(
        basal
    )

    bolus_units.append(
        bolus
    )

    total_insulin.append(
        basal + bolus
    )


eaten = sum(
    carbs
)

planned_total = sum(
    grams
    for _, grams
    in planned
)


print()

print(
    f"Tervezett CH: "
    f"{planned_total:.0f} g"
)

print(
    f"Elfogyasztott CH: "
    f"{eaten:.0f} g"
)

print(
    {
        key: round(value, 2)
        for key, value
        in env.session.metrics().items()
    }
)


# ---------------------------------------------------------
# Grafikon
# ---------------------------------------------------------

fig, (
    ax1,
    ax2,
    ax3,
) = plt.subplots(
    3,
    1,
    figsize=(12, 10),
    sharex=True,
)


ax1.bar(
    times,
    carbs,
    width=0.02,
    label="Szenhidrat (g)",
)

ax1.set_ylabel(
    "Szenhidrat [g]"
)

ax1.set_title(
    "Bolus PPO teljesitmeny "
    f"({a.patient}, {a.days} nap)"
)

ax1.grid(
    True
)

ax1.legend()


ax2.plot(
    times,
    basal_units,
    label="Basal [U / step]",
)

ax2.plot(
    times,
    bolus_units,
    label="PPO bolus [U]",
)

ax2.plot(
    times,
    total_insulin,
    label="Osszes inzulin [U]",
    alpha=0.6,
)

ax2.set_ylabel(
    "Inzulin [U]"
)

ax2.grid(
    True
)

ax2.legend()


ax3.plot(
    times,
    bgs,
    label="CGM",
)

ax3.axhline(
    180,
    linestyle="--",
    label="180 mg/dL",
)

ax3.axhline(
    70,
    linestyle="--",
    label="70 mg/dL",
)

ax3.set_xlabel(
    "Idopont"
)

ax3.set_ylabel(
    "CGM [mg/dL]"
)

ax3.grid(
    True
)

ax3.legend()


midnight = (
    times[0].normalize()
)

for day in range(
    1,
    a.days
):
    for ax in (
        ax1,
        ax2,
        ax3,
    ):
        ax.axvline(
            midnight
            + pd.Timedelta(
                days=day
            ),
            linestyle=":",
            alpha=0.6,
        )


plt.tight_layout()
plt.show()