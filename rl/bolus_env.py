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
        meal_only=True,
        meal_window_min=60.0,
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
        self.meal_only = bool(meal_only)
        self.meal_window_min = float(meal_window_min)

        # PPO action marad [-1, 1].
        # -1 -> 0 U bolus, 1 -> max_bolus_units U bolus  ]
        self.action_space = self.action_space.__class__(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

    def to_bolus_units(self, action):
        """PPO action [-1, 1] -> bolus [0, max_bolus_units] U."""
        a = float(
            np.clip(
                np.asarray(action).reshape(-1)[0],
                -1.0,
                1.0,
            )
        )

        return (a + 1.0) * 0.5 * self.max_bolus_units
    
    def _meal_in_recent_window(self):
        """Volt-e CHO bevitel az elmúlt meal_window_min percben."""
        steps = max(
            1,
            int(np.ceil(
                self.meal_window_min / self.session.env.sample_time
            ))
        )

        recent_rows = self.session.log[-steps:]

        return any(
            float(row.get("cho", 0.0)) > 0.0
            for row in recent_rows
        )

    def _bolus_in_recent_window(self):
        """Az elmúlt meal_window_min percben beadott bolus összesen, Unitban."""
        steps = max(
            1,
            int(np.ceil(
                self.meal_window_min / self.session.env.sample_time
            ))
        )

        recent_rows = self.session.log[-steps:]

        return sum(
            float(row.get("bolus", 0.0))
            for row in recent_rows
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

        meal_active = obs_before["cho"] > 0.0
        meal_window_active = self._meal_in_recent_window()
        recent_bolus_units = self._bolus_in_recent_window()

        remaining_bolus_units = max(
            0.0,
            self.max_bolus_units - recent_bolus_units,
        )

        if self.meal_only and not meal_window_active:
            bolus_units = 0.0
        else:
            bolus_units = min(
                requested_bolus_units,
                remaining_bolus_units,
            )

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
                "recent_bolus_units": recent_bolus_units,
                "remaining_bolus_units": remaining_bolus_units,

                # éppen az előző stepben volt CHO
                "meal_active": meal_active,

                # elmúlt 60 percben volt CHO
                "meal_window_active": meal_window_active,
            }
        )
        return self.to_vector(obs), reward, terminated, truncated, info
