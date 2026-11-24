"""PPO tanítás: fix basal + RL által választott bolus.

Combined verzió:
- PPO 3 percenként választ bolust
- power action mapping
- custom meal generator
- VecNormalize
- checkpoint + validation
- checkpointonként VecNormalize mentés
"""

import argparse
from pathlib import Path

import torch.nn as nn

from stable_baselines3 import PPO

from stable_baselines3.common.callbacks import (
    BaseCallback,
)

from stable_baselines3.common.env_util import (
    make_vec_env,
)

from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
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


VALIDATION_SEEDS = [
    200,
    201,
    202,
]


VALIDATION_COLUMNS = [
    "patient",
    "seed",
    "completed",
    "failure",
    "failure_bg",
    "hours_completed",
    "TIR",
    "TBR70",
    "TBR54",
    "TAR180",
    "TAR250",
    "mean_bg",
    "CV",
    "LBGI",
    "HBGI",
    "RI",
    "min_bg",
    "max_bg",
]


def readable_validation_df(
    df,
):
    out = df[
        VALIDATION_COLUMNS
    ].copy()

    numeric_cols = [
        "failure_bg",
        "hours_completed",
        "TIR",
        "TBR70",
        "TBR54",
        "TAR180",
        "TAR250",
        "mean_bg",
        "CV",
        "LBGI",
        "HBGI",
        "RI",
        "min_bg",
        "max_bg",
    ]

    out[numeric_cols] = (
        out[numeric_cols]
        .round(2)
    )

    return out


class ValidationCheckpointCallback(
    BaseCallback
):
    def __init__(
        self,
        checkpoint_every,
        checkpoint_dir,
        name_prefix,
        patient,
        validation_hours,
        safety,
        reward,
        max_bolus_units,
        action_power,
        low_limit,
        high_limit,
    ):
        super().__init__(
            verbose=0
        )

        self.checkpoint_every = int(
            checkpoint_every
        )

        self.next_checkpoint = int(
            checkpoint_every
        )

        self.checkpoint_dir = Path(
            checkpoint_dir
        )

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.name_prefix = (
            name_prefix
        )

        self.patient = patient

        self.validation_hours = (
            validation_hours
        )

        self.safety = safety
        self.reward = reward

        self.max_bolus_units = (
            max_bolus_units
        )

        self.action_power = (
            action_power
        )

        self.low_limit = (
            low_limit
        )

        self.high_limit = (
            high_limit
        )

    def _on_step(
        self,
    ):
        if (
            self.num_timesteps
            < self.next_checkpoint
        ):
            return True

        checkpoint_steps = (
            self.next_checkpoint
        )

        stem = (
            f"{self.name_prefix}_"
            f"{checkpoint_steps}_steps"
        )

        model_path = (
            self.checkpoint_dir
            / stem
        )

        csv_path = (
            self.checkpoint_dir
            / f"{stem}_validation.csv"
        )

        print()

        print(
            "=== CHECKPOINT "
            f"{checkpoint_steps:,} "
            "TIMESTEP ==="
        )

        self.model.save(
            str(model_path)
        )

        training_env = (
            self.model.get_env()
        )

        vec_normalize = None

        if isinstance(
            training_env,
            VecNormalize,
        ):
            vec_normalize = (
                training_env
            )

            vec_path = (
                self.checkpoint_dir
                / (
                    f"{stem}"
                    "_vecnormalize.pkl"
                )
            )

            vec_normalize.save(
                str(vec_path)
            )

            print(
                "VecNormalize mentve: "
                f"{vec_path}"
            )

        validation = (
            evaluate_bolus_model(
                self.model,
                patients=[
                    self.patient
                ],
                seeds=VALIDATION_SEEDS,
                hours=self.validation_hours,
                safety=self.safety,
                reward=self.reward,
                max_bolus_units=(
                    self.max_bolus_units
                ),
                action_power=(
                    self.action_power
                ),
                low_limit=(
                    self.low_limit
                ),
                high_limit=(
                    self.high_limit
                ),
                deterministic=True,
                failure_dir=None,

                vec_normalize=(
                    vec_normalize
                ),

                meal_generator=(
                    generate_meals
                ),
            )
        )

        validation = (
            readable_validation_df(
                validation
            )
        )

        validation.to_csv(
            csv_path,
            index=False,
        )

        mean_tir = (
            validation["TIR"]
            .mean()
        )

        mean_tbr70 = (
            validation["TBR70"]
            .mean()
        )

        print(
            "Checkpoint mentve: "
            f"{model_path}.zip"
        )

        print(
            "Validation mentve: "
            f"{csv_path}"
        )

        print(
            f"Mean TIR: "
            f"{mean_tir:.2f}% | "
            f"Mean TBR70: "
            f"{mean_tbr70:.2f}%"
        )

        self.next_checkpoint += (
            self.checkpoint_every
        )

        return True


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--steps",
        type=int,
        default=100_000,
    )

    ap.add_argument(
        "--envs",
        type=int,
        default=4,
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
            "tir_v2",
            "risk_diff",
            "bump",
            "bump_hypo_pen",
        ],
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    ap.add_argument(
        "--hours",
        type=float,
        default=72.0,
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
        "--validation-hours",
        type=float,
        default=168.0,
    )

    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=50_000,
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
        "--normalize",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            "VecNormalize. "
            "Kikapcsolas: --no-normalize"
        ),
    )

    ap.add_argument(
        "--out",
        default="models/ppo_bolus",
    )

    a = ap.parse_args()

    Path(
        a.out
    ).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    env_kwargs = dict(
        patient=a.patient,
        reward=a.reward,
        hours=a.hours,

        max_bolus_units=(
            a.max_bolus
        ),

        action_power=(
            a.action_power
        ),

        safety=(
            not a.no_safety
        ),

        # CUSTOM MEAL
        meal_generator=(
            generate_meals
        ),
    )

    env = make_vec_env(
        BolusGlucoEnv,
        n_envs=a.envs,
        seed=a.seed,
        env_kwargs=env_kwargs,

        vec_env_cls=(
            SubprocVecEnv
            if a.envs > 1
            else None
        ),
    )

    if a.normalize:
        env = VecNormalize(
            env,

            norm_obs=True,
            norm_reward=True,

            clip_obs=10.0,

            # Egyezzen a PPO gammával.
            gamma=0.99,
        )

    policy_kwargs = dict(
        activation_fn=nn.ELU,
        log_std_init=-1.5,
    )

    model = PPO(
        "MlpPolicy",
        env,

        seed=a.seed,
        verbose=1,

        tensorboard_log=(
            "logs/"
        ),

        n_steps=480,
        batch_size=64,

        learning_rate=1e-4,

        gamma=0.995,
        gae_lambda=0.95,

        ent_coef=0.0005,
        

        policy_kwargs=(
            policy_kwargs
        ),
    )

    checkpoint_dir = Path(
        f"{a.out}_checkpoints"
    )

    checkpoint_callback = (
        ValidationCheckpointCallback(
            checkpoint_every=(
                a.checkpoint_every
            ),

            checkpoint_dir=(
                checkpoint_dir
            ),

            name_prefix=(
                Path(a.out).name
            ),

            patient=a.patient,

            validation_hours=(
                a.validation_hours
            ),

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
        )
    )

    model.learn(
        total_timesteps=(
            a.steps
        ),

        tb_log_name=(
            f"ppo_bolus_"
            f"{a.reward}_"
            f"seed{a.seed}"
        ),

        callback=(
            checkpoint_callback
        ),
    )

    model.save(
        a.out
    )

    if a.normalize:
        env.save(
            f"{a.out}"
            "_vecnormalize.pkl"
        )

    df = evaluate_bolus_model(
        model,

        patients=[
            a.patient
        ],

        seeds=(
            VALIDATION_SEEDS
        ),

        hours=(
            a.validation_hours
        ),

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
            f"{a.out}_failures"
        ),

        vec_normalize=(
            env
            if a.normalize
            else None
        ),

        meal_generator=(
            generate_meals
        ),
    )

    df = readable_validation_df(
        df
    )

    print()

    print(
        "Bolus-PPO validation "
        f"({a.patient}, "
        f"seedek "
        f"{VALIDATION_SEEDS}, "
        f"{a.validation_hours:g} "
        "ora/seed):"
    )

    print()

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
                "TAR250",
                "mean_bg",
                "min_bg",
                "max_bg",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        f"Mean TIR: "
        f"{df['TIR'].mean():.2f}% | "
        f"Mean TBR70: "
        f"{df['TBR70'].mean():.2f}%"
    )

    validation_path = (
        f"{a.out}"
        "_validation.csv"
    )

    df.to_csv(
        validation_path,
        index=False,
    )

    print()

    print(
        "Validacios eredmenyek mentve: "
        f"{validation_path}"
    )

    env.close()


if __name__ == "__main__":
    main()