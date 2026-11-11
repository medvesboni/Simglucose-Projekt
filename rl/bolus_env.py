"""PPO környezet, ahol az RL a bolust vezérli, a basal pedig fix.

MVP (2026-11):
- basal = basal_ss minden lépésben (a safety szükség esetén felfüggesztheti)
- az automatikus BBController bolus ki van kapcsolva
- PPO action <= 0 -> 0 U bolus
- PPO action (0, 1] -> lineárisan 0..max_bolus_units U
- alapból akkor enged bolust, ha az elmúlt meal_window_min percben volt CHO bevitel

A simglucose belül U/perc rátát vár bolushoz is, ezért a step bolus-mennyiségét
elosztjuk a sample_time-mal.
"""
import numpy as np

from glucoframe.gym_env import GlucoEnv


class BolusGlucoEnv(GlucoEnv):
    """GlucoEnv-variáns fix basallal és PPO által választott bolussal."""

    def __init__(
        self,
        patient="adult#001",
        seed=None,
        hours=72,
        patients=None,
        seed_pool=None,
        max_bolus_units=5.0,
        action_power=12.0,
        **kwargs,
    ):
        if max_bolus_units <= 0:
            raise ValueError("max_bolus_units legyen pozitív")

        # Ebben a környezetben a framework nem ad automatikus meal bolust.
        kwargs["hybrid_bolus"] = False
        super().__init__(
            patient=patient,
            seed=seed,
            hours=hours,
            patients=patients,
            seed_pool=seed_pool,
            **kwargs,
        )
        self.max_bolus_units = float(max_bolus_units)
        self.action_power = float(action_power)

        if self.max_bolus_units <= 0:
            raise ValueError("max_bolus_units legyen pozitiv")

        if self.action_power <= 0:
            raise ValueError("action_power legyen pozitiv")

        # PPO action marad [-1, 1].
        # -1 -> 0 U bolus, 1 -> max_bolus_units U bolus  ]
        self.action_space = self.action_space.__class__(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

    def to_bolus_units(self, action):
        """PPO action [-1, 1] -> bolus [0, max_bolus_units] U.

        Nemlinearis mapping:
            bolus = max_bolus * ((action + 1) / 2) ** action_power

        action_power=12 mellett kb.:
            -1.00 -> 0 U
            0.00 -> 0.0012 U
            +0.50 -> 0.158 U
            +0.75 -> 1.01 U
            +1.00 -> 5 U
        """
        a = float(
            np.clip(
                np.asarray(action).reshape(-1)[0],
                -1.0,
                1.0,
            )
        )

        normalized_action = (a + 1.0) / 2.0

        return (
            self.max_bolus_units
            * normalized_action ** self.action_power
        )
    
    


    def step(self, action):
        # Az observation a legutóbbi step étkezési információját tartalmazza.
        obs_before = self.session.observation()
        raw_action = float(
            np.clip(
                np.asarray(action).reshape(-1)[0],
                -1.0,
                1.0,
            )
        )

        requested_bolus_units = self.to_bolus_units(action)

        # V3:
        # nincs meal gate es nincs 60 perces rolling bolus limit.
        # A PPO minden 3 perces stepben kozvetlenul valaszt bolust.
        bolus_units = requested_bolus_units

        # A simglucose bolust is U/perc rátaként várja.
        bolus_rate = bolus_units / self.session.env.sample_time

        obs, reward, terminated, truncated, info = self.session.step(
            self.session.basal_ss,
            bolus=bolus_rate,
        )
        info = dict(info)
        info.update(
            {
                "ppo_action": raw_action,
                "requested_bolus_units": requested_bolus_units,
                "bolus_units": bolus_units,
                "action_power": self.action_power,
            }
        )
        return self.to_vector(obs), reward, terminated, truncated, info
