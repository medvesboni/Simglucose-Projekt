import gymnasium as gym
import numpy as np

from glucoframe.core.session import BASAL_RANGE, HISTORY_LEN, SimSession


class GlucoEnv(gym.Env):
    """Gymnasium-adapter az RL-nek: közvetlenül a core-t hívja, HTTP nélkül.

    Akció: a in [-1, 1] -> bázis = basal_ss * 3**a  (a=0 a nyugalmi bázis).
    """

    def __init__(self, patient="adult#001", seed=0, hours=24, **kwargs):
        self.kwargs = dict(patient=patient, hours=hours, **kwargs)
        self.session = SimSession(seed=seed, **self.kwargs)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                shape=(HISTORY_LEN + 4,), dtype=np.float32)

    @staticmethod
    def to_vector(obs):
        angle = 2 * np.pi * obs["minute_of_day"] / 1440
        return np.array([*(np.array(obs["cgm_history"]) / 100.0),
                         obs["iob"], obs["cho"] / 10.0,
                         np.sin(angle), np.cos(angle)], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:   # új seed -> új forgatókönyv és szenzorzaj
            self.session = SimSession(seed=seed, **self.kwargs)
        return self.to_vector(self.session.reset()), {}

    def step(self, action):
        basal = self.session.basal_ss * BASAL_RANGE ** float(np.clip(action[0], -1, 1))
        obs, reward, terminated, truncated, info = self.session.step(basal)
        return self.to_vector(obs), reward, terminated, truncated, info
