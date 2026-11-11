import gymnasium as gym
import numpy as np

from glucoframe.core.session import (BASAL_RANGE, HISTORY_LEN, PATIENTS, RESERVED_SEEDS,
                                     SimSession)

TRAIN_SEEDS = tuple(range(100))   # alapértelmezett tanító seedek: 0..99 (a teszt 100-102 kimarad)
# Bólus módban a=1 annyi inzulin, amennyi 15 g szénhidráthoz kell: ennyit eszik a beteg egy
# 3 perces lépésben legfeljebb (5 g/perc). Nagyobb adag több egymást követő lépésben adható.
BOLUS_ACTION_CARBS_G = 15.0


class GlucoEnv(gym.Env):
    """Gymnasium-adapter az RL-nek: közvetlenül a core-t hívja, HTTP nélkül.

    Akció: a in [-1, 1], a session control módja szerint:
      control="bolus" (alapértelmezés): bólus = max(0, a) * 15 g / carb_ratio  (U; a<=0: nincs bólus)
      control="basal": bázis = basal_ss * 3**a  (a=0 a nyugalmi bázis)

    Minden reset() új napot sorsol a seed_pool-ból (és új beteget a patients-ből),
    különben az ügynök egyetlen napot tanulna meg. A sorsolás az env saját
    véletlenszám-generátorából jön: a `seed` (vagy reset(seed=...)) ezt seedeli,
    így egy tanítás egyetlen számból reprodukálható.
    seed=None (alapértelmezés): véletlen kezdőállapot. Párhuzamos enveknél ez kell,
    különben mind ugyanazt a napsorozatot játszaná; a reprodukálhatóságot ilyenkor
    az SB3 adja (PPO(seed=...) vagy make_vec_env(seed=...) envenként más seedet oszt).
    Rögzített nap hibakereséshez: seed_pool=[k].
    """

    def __init__(self, patient="adult#001", seed=None, hours=24,
                 patients=None, seed_pool=None, **kwargs):
        self.patients = list(patients) if patients else [patient]
        self.seed_pool = [int(s) for s in (TRAIN_SEEDS if seed_pool is None else seed_pool)]
        unknown = [p for p in self.patients if p not in PATIENTS]
        if unknown:
            raise ValueError(f"Ismeretlen beteg: {unknown}")
        reserved = sorted(set(self.seed_pool) & set(RESERVED_SEEDS))
        if reserved or not self.seed_pool:
            raise ValueError(f"A seed_pool üres, vagy tesztre fenntartott seedet tartalmaz: {reserved}")
        self.kwargs = dict(hours=hours, **kwargs)
        self._first_seed = seed
        self.session = None           # az első reset() hozza létre
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                shape=(HISTORY_LEN + 4,), dtype=np.float32)

    @staticmethod
    def to_vector(obs):
        angle = 2 * np.pi * obs["minute_of_day"] / 1440
        return np.array([*(np.array(obs["cgm_history"]) / 100.0),
                         obs["iob"], obs["cho"] / 10.0,
                         np.sin(angle), np.cos(angle)], dtype=np.float32)

    @staticmethod
    def to_action(obs, action):
        """Akció [-1, 1] -> a session akciója (bólus U vagy bázis U/perc), a betegre skálázva."""
        if obs["control"] == "bolus":
            a = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
            return max(0.0, a) * BOLUS_ACTION_CARBS_G / obs["carb_ratio"]
        return GlucoEnv.to_basal(obs["basal_ss"], action)

    @staticmethod
    def to_basal(basal_ss, action):
        """Akció [-1, 1] -> bázis (U/perc) a beteg nyugalmi bázisához viszonyítva."""
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
        return basal_ss * BASAL_RANGE ** a

    def reset(self, seed=None, options=None):
        if seed is None:              # az első reset a konstruktor seedjét használja
            seed, self._first_seed = self._first_seed, None
        super().reset(seed=seed)
        day = int(self.np_random.choice(self.seed_pool))
        patient = str(self.np_random.choice(self.patients))
        self.session = SimSession(patient, seed=day, **self.kwargs)
        return self.to_vector(self.session.observation()), {"patient": patient, "seed": day}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.session.step(
            self.to_action(self.session.observation(), action))
        return self.to_vector(obs), reward, terminated, truncated, info


def as_policy(model, deterministic=True, vec_normalize=None):
    """Betanított SB3-modell -> policy(obs) a közös kiértékelőhöz (evaluate.py).

    Így az RL-megoldás ugyanúgy mérhető a tesztkészleten, mint a többi,
    és a GlucoEnv-nek soha nem kell tesztseedet látnia.
    vec_normalize: ha a tanítás VecNormalize-zal ment, azt is add át, különben
    a modell normalizálatlan megfigyelést kap, és csendben rosszul teljesít.
    """
    def policy(obs):
        vec = GlucoEnv.to_vector(obs)
        if vec_normalize is not None:
            vec = vec_normalize.normalize_obs(vec)
        action, _ = model.predict(vec, deterministic=deterministic)
        return GlucoEnv.to_action(obs, action)
    return policy
