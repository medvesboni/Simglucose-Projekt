"""Betanított PPO-modell mint policy(obs) a közös kiértékelőhöz.

python -m glucoframe.evaluate examples.ppo_policy:policy --name ppo --out results/ppo.csv

Más modellfájl: a PPO_MODEL környezeti változóval (alapértelmezés: models/ppo).
"""
import os

from stable_baselines3 import PPO

from glucoframe.gym_env import as_policy

policy = as_policy(PPO.load(os.environ.get("PPO_MODEL", "models/ppo")))
