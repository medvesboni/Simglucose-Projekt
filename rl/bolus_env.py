"""PPO környezet, ahol az RL a bolust vezérli, a basal pedig fix.

- basal = basal_ss
- automatikus BBController bolus kikapcsolva
- PPO 3 percenként választ bolust
- action [-1, 1]
- nemlineáris action -> bolus mapping
- opcionális custom meal generator
"""

import numpy as np

from glucoframe.gym_env import GlucoEnv


class BolusGlucoEnv(GlucoEnv):
    def __init__(
        self,
        patient="adult#001",
        seed=None,
        hours=72,
        patients=None,
        seed_pool=None,
        max_bolus_units=5.0,
        action_power=10.0,
        meal_generator=None,
        **kwargs,
    ):
        if max_bolus_units <= 0:
            raise ValueError(
                "max_bolus_units legyen pozitiv"
            )

        if action_power <= 0:
            raise ValueError(
                "action_power legyen pozitiv"
            )

        # Az automatikus BBController bolust kikapcsoljuk.
        kwargs["hybrid_bolus"] = False

        super().__init__(
            patient=patient,
            seed=seed,
            hours=hours,
            patients=patients,
            seed_pool=seed_pool,

            # EZ KELL A CUSTOM MEALHEZ.
            meal_generator=meal_generator,

            **kwargs,
        )

        self.max_bolus_units = float(
            max_bolus_units
        )

        self.action_power = float(
            action_power
        )

        self.action_space = (
            self.action_space.__class__(
                low=-1.0,
                high=1.0,
                shape=(1,),
                dtype=np.float32,
            )
        )

    def to_bolus_units(
        self,
        action,
    ):
        a = float(
            np.clip(
                np.asarray(action)
                .reshape(-1)[0],
                -1.0,
                1.0,
            )
        )

        normalized_action = (
            a + 1.0
        ) / 2.0

        return (
            self.max_bolus_units
            * normalized_action
            ** self.action_power
        )

    def step(
        self,
        action,
    ):
        raw_action = float(
            np.clip(
                np.asarray(action)
                .reshape(-1)[0],
                -1.0,
                1.0,
            )
        )

        requested_bolus_units = (
            self.to_bolus_units(
                action
            )
        )

        bolus_units = (
            requested_bolus_units
        )

        bolus_rate = (
            bolus_units
            / self.session.env.sample_time
        )

        (
            obs,
            reward,
            terminated,
            truncated,
            info,
        ) = self.session.step(
            self.session.basal_ss,
            bolus=bolus_rate,
        )

        info = dict(info)

        info.update(
            {
                "ppo_action":
                    raw_action,

                "requested_bolus_units":
                    requested_bolus_units,

                "bolus_units":
                    bolus_units,

                "action_power":
                    self.action_power,
            }
        )

        return (
            self.to_vector(obs),
            reward,
            terminated,
            truncated,
            info,
        )