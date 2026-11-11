"""PPO tanítás: fix basal + RL által választott bolus.

V3:
- PPO döntés 3 percenként
- training episode alapból 72 óra
- PPO rollout: 480 step = 24 szimulált óra / env
- ELU activation
- nemlineáris action -> bolus mapping
- alapértelmezett action_power = 10
- nincs meal gate
- nincs 60 perces bolus budget
- checkpoint + validation adott timestepenként
- validation alapból 168 óra = 7 nap

Példa:
python rl/train_bolus_ppo.py --steps 100000 --envs 4 \
    --patient adult#001 --hours 72 --validation-hours 168 \
    --max-bolus 5 --action-power 10 --reward tir \
    --out models/ppo_bolus_v3_tir10_100k
"""

import argparse
from pathlib import Path

import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from bolus_env import BolusGlucoEnv
from bolus_eval import evaluate_bolus_model


VALIDATION_SEEDS = [200, 201, 202]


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


def readable_validation_df(df):
    """Egységes, könnyen olvasható validation DataFrame."""
    out = df[VALIDATION_COLUMNS].copy()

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

    out[numeric_cols] = out[numeric_cols].round(2)

    return out


class ValidationCheckpointCallback(BaseCallback):
    """Checkpoint mentése és azonnali validation.

    Például checkpoint_every=50000 esetén:
        50k
        100k
        150k
        ...

    Minden checkpoint mellé külön validation CSV készül.
    """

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
        super().__init__(verbose=0)

        self.checkpoint_every = int(checkpoint_every)
        self.next_checkpoint = int(checkpoint_every)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.name_prefix = name_prefix

        self.patient = patient
        self.validation_hours = validation_hours
        self.safety = safety
        self.reward = reward
        self.max_bolus_units = max_bolus_units
        self.action_power = action_power
        self.low_limit = low_limit
        self.high_limit = high_limit

    def _on_step(self):
        # num_timesteps már az összes párhuzamos env
        # összesített timestep-száma.
        if self.num_timesteps < self.next_checkpoint:
            return True

        checkpoint_steps = self.next_checkpoint

        stem = (
            f"{self.name_prefix}_"
            f"{checkpoint_steps}_steps"
        )

        model_path = self.checkpoint_dir / stem

        csv_path = self.checkpoint_dir / (
            f"{stem}_validation.csv"
        )

        print()
        print(
            f"=== CHECKPOINT "
            f"{checkpoint_steps:,} TIMESTEP ==="
        )

        # Modell mentése.
        self.model.save(
            str(model_path)
        )

        # Azonnali validation ugyanazzal a modellel.
        validation = evaluate_bolus_model(
            self.model,
            patients=[self.patient],
            seeds=VALIDATION_SEEDS,
            hours=self.validation_hours,
            safety=self.safety,
            reward=self.reward,
            max_bolus_units=self.max_bolus_units,
            action_power=self.action_power,
            low_limit=self.low_limit,
            high_limit=self.high_limit,
            deterministic=True,

            # Checkpointonként ne generáljunk külön
            # failure log fájlokat is.
            failure_dir=None,
        )

        validation = readable_validation_df(
            validation
        )

        validation.to_csv(
            csv_path,
            index=False,
        )

        mean_tir = validation["TIR"].mean()
        mean_tbr70 = validation["TBR70"].mean()

        print(
            f"Checkpoint mentve: "
            f"{model_path}.zip"
        )

        print(
            f"Validation mentve: "
            f"{csv_path}"
        )

        print(
            f"Mean TIR: {mean_tir:.2f}% | "
            f"Mean TBR70: {mean_tbr70:.2f}%"
        )

        # Következő checkpoint küszöb.
        self.next_checkpoint += self.checkpoint_every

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
        help="Parhuzamos training kornyezetek szama",
    )

    ap.add_argument(
        "--patient",
        default="adult#001",
    )

    ap.add_argument(
        "--reward",
        default="tir",
        choices=[
            "tir",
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
        help=(
            "Egy training episode hossza oraban; "
            "72 = 3 folyamatos nap"
        ),
    )

    ap.add_argument(
        "--max-bolus",
        type=float,
        default=5.0,
        help="Max bolus Unitban egy 3 perces step alatt",
    )

    ap.add_argument(
        "--action-power",
        type=float,
        default=10.0,
        help="Action -> bolus mapping hatvanykitevoje",
    )

    ap.add_argument(
        "--validation-hours",
        type=float,
        default=168.0,
        help=(
            "Validation epizod hossza oraban; "
            "168 = 7 nap"
        ),
    )

    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=50_000,
        help=(
            "Modell checkpoint mentese es validalasa "
            "ennyi total timestepenkent"
        ),
    )

    ap.add_argument(
        "--low-limit",
        type=float,
        default=54.0,
        help=(
            "Validation leall, ha true BG "
            "ezt eleri vagy ez ala megy"
        ),
    )

    ap.add_argument(
        "--high-limit",
        type=float,
        default=None,
        help=(
            "Opcionalis felso validation stop limit "
            "mg/dL-ben"
        ),
    )

    ap.add_argument(
        "--no-safety",
        action="store_true",
    )

    ap.add_argument(
        "--out",
        default="models/ppo_bolus",
    )

    a = ap.parse_args()

    # Output mappa létrehozása.
    Path(a.out).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # TRAINING ENVIRONMENT
    # ---------------------------------------------------------

    env_kwargs = dict(
        patient=a.patient,
        reward=a.reward,
        hours=a.hours,
        max_bolus_units=a.max_bolus,
        action_power=a.action_power,
        safety=not a.no_safety,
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

    # ---------------------------------------------------------
    # PPO POLICY
    # ---------------------------------------------------------

    policy_kwargs = dict(
        activation_fn=nn.ELU,
        log_std_init=-1.5,
    )

    model = PPO(
        "MlpPolicy",
        env,

        seed=a.seed,
        verbose=1,
        tensorboard_log="logs/",

        # 480 * 3 perc = 1440 perc = 24 óra.
        #
        # A PPO továbbra is 3 percenként dönt,
        # csak 480 step után történik policy update.
        n_steps=480,

        batch_size=64,

        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,

        policy_kwargs=policy_kwargs,
    )

    # ---------------------------------------------------------
    # CHECKPOINT + VALIDATION CALLBACK
    # ---------------------------------------------------------

    checkpoint_dir = Path(
        f"{a.out}_checkpoints"
    )

    checkpoint_callback = ValidationCheckpointCallback(
        checkpoint_every=a.checkpoint_every,
        checkpoint_dir=checkpoint_dir,
        name_prefix=Path(a.out).name,

        patient=a.patient,
        validation_hours=a.validation_hours,

        safety=not a.no_safety,
        reward=a.reward,

        max_bolus_units=a.max_bolus,
        action_power=a.action_power,

        low_limit=a.low_limit,
        high_limit=a.high_limit,
    )

    # ---------------------------------------------------------
    # TRAINING
    # ---------------------------------------------------------

    model.learn(
        total_timesteps=a.steps,
        tb_log_name=(
            f"ppo_bolus_"
            f"{a.reward}_"
            f"seed{a.seed}"
        ),
        callback=checkpoint_callback,
    )

    # Végső modell mentése.
    model.save(a.out)

    env.close()

    # ---------------------------------------------------------
    # FINAL VALIDATION
    # ---------------------------------------------------------

    df = evaluate_bolus_model(
        model,
        patients=[a.patient],
        seeds=VALIDATION_SEEDS,

        hours=a.validation_hours,

        safety=not a.no_safety,
        reward=a.reward,

        max_bolus_units=a.max_bolus,
        action_power=a.action_power,

        low_limit=a.low_limit,
        high_limit=a.high_limit,

        # A végső modellnél a failure logokat
        # továbbra is elmentjük.
        failure_dir=f"{a.out}_failures",
    )

    df = readable_validation_df(df)

    print()
    print(
        f"Bolus-PPO validation "
        f"({a.patient}, "
        f"seedek {VALIDATION_SEEDS}, "
        f"{a.validation_hours:g} ora/seed):"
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

    # Csak egy validation CSV.
    # Nincs külön validation_summary.csv.
    validation_path = (
        f"{a.out}_validation.csv"
    )

    df.to_csv(
        validation_path,
        index=False,
    )

    print()
    print(
        f"Validacios eredmenyek mentve: "
        f"{validation_path}"
    )


if __name__ == "__main__":
    # Windows + SubprocVecEnv miatt szükséges.
    main()