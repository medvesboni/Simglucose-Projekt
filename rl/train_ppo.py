"""Kiinduló PPO-tanítás a GlucoEnv-en. Sablon az RL-megoldáshoz, szabadon átírható.

python examples/train_ppo.py --steps 100000 --envs 4 --out models/ppo

A végén a validációs seedeken (200-202) mér: ezek se nem tanító (0-99), se nem
teszt (100-102) seedek, így hangolásra használhatók. A végső szám a közös
kiértékelőből jön, lásd examples/ppo_policy.py.
"""
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from glucoframe import evaluate
from glucoframe.gym_env import GlucoEnv, as_policy

VALIDATION_SEEDS = [200, 201, 202]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--envs", type=int, default=1, help="párhuzamos környezetek száma")
    ap.add_argument("--patient", default="adult#001")
    ap.add_argument("--reward", default="tir", choices=["tir", "risk_diff"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/ppo")
    a = ap.parse_args()

    # make_vec_env minden envnek más seedet ad (seed, seed+1, ...): más-más napokat látnak
    env = make_vec_env(GlucoEnv, n_envs=a.envs, seed=a.seed,
                       env_kwargs=dict(patient=a.patient, reward=a.reward),
                       vec_env_cls=SubprocVecEnv if a.envs > 1 else None)
    model = PPO(
        "MlpPolicy",
        env,
        seed=a.seed,
        verbose=1,
        tensorboard_log="logs/"
    )       
    model.learn(
        total_timesteps=a.steps,
        tb_log_name=f"ppo_{a.reward}"
    )
    model.save(a.out)
    env.close()

    df = evaluate.evaluate(
        as_policy(model),
        "ppo",
        patients=[a.patient],
        seeds=VALIDATION_SEEDS
    )

    print(f"\nValidáció ({a.patient}, seedek {VALIDATION_SEEDS}):")

    summary = df[["TIR", "TBR70", "TBR54", "TAR180", "CV"]].mean().round(2)

    print(summary)

    validation_path = f"{a.out}_validation.csv"
    df.to_csv(validation_path, index=False)

    print(f"\nValidációs eredmények mentve: {validation_path}")


if __name__ == "__main__":   # Windows + SubprocVecEnv miatt kötelező
    main()
