"""PPO tanítás: fix basal + RL által választott meal bolus, 3 napos episode-ok.

Példa:
python rl/train_bolus_ppo.py --steps 100000 --envs 4 --patient adult#001 \
    --hours 72 --max-bolus 3 --out models/ppo_bolus_100k
"""
import argparse
from pathlib import Path
#from numpy import rint
import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
#from tensorboard import summary

from bolus_env import BolusGlucoEnv
from bolus_eval import evaluate_bolus_model


VALIDATION_SEEDS = [200, 201, 202]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--envs", type=int, default=4, help="párhuzamos környezetek száma")
    ap.add_argument("--patient", default="adult#001")
    ap.add_argument("--reward", default="tir", choices=["tir", "risk_diff", "bump", "bump_hypo_pen"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=72.0,
                    help="egy training episode hossza; 72 óra = 3 folyamatos nap")
    ap.add_argument("--max-bolus", type=float, default=5.0,
                    help="max bolus Unitban egy 3 perces step alatt")
    ap.add_argument("--low-limit", type=float, default=54.0,
                    help="validation leáll, ha true BG ezt eléri/alámegy")
    ap.add_argument("--high-limit", type=float, default=None,
                    help="opcionális felső validation stop limit mg/dL")
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--out", default="models/ppo_bolus")
    ap.add_argument(
        "--meal-window-min",
        type=float,
        default=60.0,
        help="bolus engedélyezett, ha ennyi percen belül volt CHO bevitel",
    )

    a = ap.parse_args()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    env_kwargs = dict(
        patient=a.patient,
        reward=a.reward,
        hours=a.hours,
        max_bolus_units=a.max_bolus,
        meal_only=True,
        meal_window_min=a.meal_window_min,
        safety=not a.no_safety,
    )
    env = make_vec_env(
        BolusGlucoEnv,
        n_envs=a.envs,
        seed=a.seed,
        env_kwargs=env_kwargs,
        vec_env_cls=SubprocVecEnv if a.envs > 1 else None,
    )

    model = PPO(
        "MlpPolicy",
        env,
        seed=a.seed,
        verbose=1,
        tensorboard_log="logs/",
        policy_kwargs={
        "log_std_init": -1.5,},
    )
    model.learn(
        total_timesteps=a.steps,
        tb_log_name=f"ppo_bolus_{a.reward}_seed{a.seed}",
    )
    model.save(a.out)
    env.close()

    df = evaluate_bolus_model(
        model,
        patients=[a.patient],
        seeds=VALIDATION_SEEDS,
        hours=a.hours,
        safety=not a.no_safety,
        reward=a.reward,
        max_bolus_units=a.max_bolus,
        meal_only=True,
        meal_window_min=a.meal_window_min,
        low_limit=a.low_limit,
        high_limit=a.high_limit,
        failure_dir=f"{a.out}_failures",
    )

    print(
        f"\nBolus-PPO validáció ({a.patient}, seedek {VALIDATION_SEEDS}, "
        f"{a.hours:g} óra/seed):"
    )

    #cols = ["TIR", "TBR70", "TBR54", "TAR180", "CV", "RI",
    #        "min_bg", "max_bg", "hours_completed"]
    #print(df[cols].mean(numeric_only=True).round(2))

    summary = pd.Series({
        "TIR": df["TIR"].mean(),
        "TBR70": df["TBR70"].mean(),
        "TBR54": df["TBR54"].mean(),
        "TAR180": df["TAR180"].mean(),
        "TAR250": df["TAR250"].mean(),
        "mean_bg": df["mean_bg"].mean(),
        "CV": df["CV"].mean(),
        "LBGI": df["LBGI"].mean(),
        "HBGI": df["HBGI"].mean(),
        "RI": df["RI"].mean(),

        "min_bg": df["min_bg"].min(),
        "max_bg": df["max_bg"].max(),

        "hours_completed": df["hours_completed"].mean(),
    })

    print(summary.round(2))

    print("\nEpizódok:")
    print(df[["seed", "completed", "failure", "failure_bg",
              "hours_completed", "TIR", "TBR70", "TAR180"]].to_string(index=False))

    #validation_path = f"{a.out}_validation.csv"
    #df.to_csv(validation_path, index=False)
    #print(f"\nValidációs eredmények mentve: {validation_path}")

    episode_cols = [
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

    validation_path = f"{a.out}_validation.csv"
    df[episode_cols].to_csv(
            validation_path,
            index=False,
            float_format="%.2f",
        )

    summary_path = f"{a.out}_validation_summary.csv"

    summary.rename_axis("metric").reset_index(name="value").to_csv(
        summary_path,
        index=False,
        float_format="%.2f",
    )

    print(f"\nValidációs eredmények mentve: {validation_path}")
    print(f"Összesítés mentve: {summary_path}")


if __name__ == "__main__":   # Windows + SubprocVecEnv miatt kötelező
    main()
