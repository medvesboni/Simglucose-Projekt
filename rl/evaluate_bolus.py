"""Mentett bolus-PPO hosszú kiértékelése."""

import argparse
from pathlib import Path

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

from bolus_env import (
    BolusGlucoEnv,
)

from bolus_eval import (
    evaluate_bolus_model,
)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model",
        required=True,
    )

    ap.add_argument(
        "--patient",
        default="adult#001",
    )

    ap.add_argument(
        "--reward",
        default="bump",
        choices=[
            "tir",
            "risk_diff",
            "bump",
            "bump_hypo_pen",
        ],
    )

    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[
            200,
            201,
            202,
        ],
    )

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
        default=10.0,
    )

    ap.add_argument(
        "--low-limit",
        type=float,
        default=54.0,
    )

    ap.add_argument(
        "--high-limit",
        type=float,
        default=None,
    )

    ap.add_argument(
        "--no-safety",
        action="store_true",
    )

    ap.add_argument(
        "--no-custom-meals",
        action="store_true",
    )

    ap.add_argument(
        "--vecnormalize",
        default=None,
        help=(
            "VecNormalize pkl. "
            "Ha nincs megadva, megprobalja "
            "a modell neve alapjan megtalalni."
        ),
    )

    ap.add_argument(
        "--out",
        default=(
            "results/"
            "bolus_long.csv"
        ),
    )

    ap.add_argument(
        "--failure-dir",
        default=(
            "results/"
            "bolus_failures"
        ),
    )

    a = ap.parse_args()

    model = PPO.load(
        a.model
    )

    meal_generator = (
        None
        if a.no_custom_meals
        else generate_meals
    )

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

    vec_normalize = None

    if vec_path is not None:
        dummy_env = DummyVecEnv(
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

                    safety=(
                        not a.no_safety
                    ),

                    meal_generator=(
                        meal_generator
                    ),
                )
            ]
        )

        vec_normalize = (
            VecNormalize.load(
                str(vec_path),
                dummy_env,
            )
        )

        vec_normalize.training = (
            False
        )

        vec_normalize.norm_reward = (
            False
        )

        print(
            "VecNormalize betoltve: "
            f"{vec_path}"
        )

    else:
        print(
            "VecNormalize nincs betoltve."
        )

    df = evaluate_bolus_model(
        model,

        patients=[
            a.patient
        ],

        seeds=a.seeds,

        hours=a.hours,

        safety=(
            not a.no_safety
        ),

        reward=a.reward,

        max_bolus_units=(
            a.max_bolus
        ),

        action_power=(
            a.action_power
        ),

        low_limit=(
            a.low_limit
        ),

        high_limit=(
            a.high_limit
        ),

        failure_dir=(
            a.failure_dir
        ),

        vec_normalize=(
            vec_normalize
        ),

        meal_generator=(
            meal_generator
        ),
    )

    Path(
        a.out
    ).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        a.out,
        index=False,
    )

    print(
        df[
            [
                "seed",
                "completed",
                "failure",
                "failure_bg",
                "hours_completed",
                "TIR",
                "TBR70",
                "TBR54",
                "TAR180",
                "CV",
                "RI",
                "min_bg",
                "max_bg",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nAtlag:"
    )

    print(
        df[
            [
                "TIR",
                "TBR70",
                "TBR54",
                "TAR180",
                "CV",
                "RI",
                "min_bg",
                "max_bg",
                "hours_completed",
            ]
        ]
        .mean(
            numeric_only=True
        )
        .round(2)
    )

    print(
        f"\nMentve: {a.out}"
    )


if __name__ == "__main__":
    main()