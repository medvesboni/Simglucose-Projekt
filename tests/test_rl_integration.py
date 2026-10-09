"""Csak akkor fut, ha a stable-baselines3 telepítve van (pip install -e .[rl])."""
import pytest

pytest.importorskip("stable_baselines3")

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from glucoframe import evaluate
from glucoframe.gym_env import GlucoEnv, as_policy


def current_days(venv):
    venv.reset()
    return [s.env.scenario.seed for s in venv.get_attr("session")]


def test_sb3_check_env():
    check_env(GlucoEnv(hours=1))


def test_parallel_envs_play_different_days():
    venv = DummyVecEnv([lambda: GlucoEnv(hours=1) for _ in range(4)])   # sehol nincs seed
    assert len(set(current_days(venv))) > 1


def test_make_vec_env_seed_is_reproducible():
    days = [current_days(make_vec_env(GlucoEnv, n_envs=3, seed=0, env_kwargs=dict(hours=1)))
            for _ in range(2)]
    assert days[0] == days[1]
    assert len(set(days[0])) > 1


def test_ppo_trains_and_is_scored_by_the_common_evaluator():
    venv = VecNormalize(make_vec_env(GlucoEnv, n_envs=2, seed=0,
                                     env_kwargs=dict(hours=1, reward="tir")))
    model = PPO("MlpPolicy", venv, n_steps=20, batch_size=40, seed=0)
    model.learn(total_timesteps=80)
    policy = as_policy(model, vec_normalize=venv)
    df = evaluate.evaluate(policy, "ppo", patients=["adult#001"], seeds=[5], hours=1)
    assert len(df) == 1 and 0 <= df["TIR"].iloc[0] <= 100
