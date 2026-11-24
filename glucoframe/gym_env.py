import math

import gymnasium as gym
import numpy as np

from glucoframe.core.session import (
    BASAL_RANGE,
    HISTORY_LEN,
    PATIENTS,
    RESERVED_SEEDS,
    SimSession,
    patient_weight,
)


TRAIN_SEEDS = tuple(range(100))


class GlucoEnv(gym.Env):
    def __init__(
        self,
        patient="adult#001",
        seed=None,
        hours=24,
        patients=None,
        seed_pool=None,
        lambda_smoothness=0.1,
        meal_generator=None,
        **kwargs,
    ):
        if meal_generator and kwargs.get("meals") is not None:
            raise ValueError(
                "meal_generator és meals együtt nem adható meg"
            )

        self.patients = (
            list(patients)
            if patients
            else [patient]
        )

        self.seed_pool = [
            int(s)
            for s in (
                TRAIN_SEEDS
                if seed_pool is None
                else seed_pool
            )
        ]

        unknown = [
            p
            for p in self.patients
            if p not in PATIENTS
        ]

        if unknown:
            raise ValueError(
                f"Ismeretlen beteg: {unknown}"
            )

        reserved = sorted(
            set(self.seed_pool)
            & set(RESERVED_SEEDS)
        )

        if reserved or not self.seed_pool:
            raise ValueError(
                "A seed_pool üres, vagy tesztre "
                f"fenntartott seedet tartalmaz: {reserved}"
            )

        self.hours = hours

        self.kwargs = dict(
            hours=hours,
            **kwargs,
        )

        self.meal_generator = meal_generator
        self._first_seed = seed
        self.session = None

        self.action_space = gym.spaces.Box(
            -1.0,
            1.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.observation_space = gym.spaces.Box(
            -np.inf,
            np.inf,
            shape=(HISTORY_LEN + 4,),
            dtype=np.float32,
        )

        self.lambda_smoothness = lambda_smoothness
        self.prev_action = 0.0

    @staticmethod
    def to_vector(obs):
        angle = (
            2
            * np.pi
            * obs["minute_of_day"]
            / 1440
        )

        return np.array(
            [
                *(
                    np.array(
                        obs["cgm_history"]
                    )
                    / 100.0
                ),
                obs["iob"],
                obs["cho"] / 10.0,
                np.sin(angle),
                np.cos(angle),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def to_basal(
        basal_ss,
        action,
    ):
        a = float(
            np.clip(
                np.asarray(action)
                .reshape(-1)[0],
                -1,
                1,
            )
        )

        return (
            basal_ss
            * BASAL_RANGE ** a
        )

    def _draw_meals(
        self,
        patient,
    ):
        if not self.meal_generator:
            return None

        weight = patient_weight(
            patient
        )

        meals = []

        for day in range(
            math.ceil(
                self.hours / 24
            )
        ):
            day_meals = (
                self.meal_generator(
                    weight,
                    self.np_random,
                )
            )

            meals.extend(
                (
                    time + 24.0 * day,
                    grams,
                )
                for time, grams
                in day_meals
            )

        return [
            (time, grams)
            for time, grams
            in meals
            if time < self.hours
        ]

    def reset(
        self,
        seed=None,
        options=None,
    ):
        if seed is None:
            seed = self._first_seed
            self._first_seed = None

        super().reset(
            seed=seed
        )

        day = int(
            self.np_random.choice(
                self.seed_pool
            )
        )

        patient = str(
            self.np_random.choice(
                self.patients
            )
        )

        meals = self._draw_meals(
            patient
        )

        if meals is None:
            self.session = SimSession(
                patient,
                seed=day,
                **self.kwargs,
            )

            meals = self.kwargs.get(
                "meals"
            )

        else:
            self.session = SimSession(
                patient,
                seed=day,
                meals=meals,
                **self.kwargs,
            )

        self.prev_action = 0.0

        return (
            self.to_vector(
                self.session.observation()
            ),
            {
                "patient": patient,
                "seed": day,
                "meals": meals,
            },
        )

    def step(
        self,
        action,
    ):
        action_val = float(
            np.clip(
                np.asarray(action)
                .reshape(-1)[0],
                -1,
                1,
            )
        )

        action_diff = (
            action_val
            - self.prev_action
        )

        smoothness_penalty = (
            self.lambda_smoothness
            * action_diff ** 2
        )

        basal = self.to_basal(
            self.session.basal_ss,
            action,
        )

        (
            obs,
            reward,
            terminated,
            truncated,
            info,
        ) = self.session.step(
            basal
        )

        adjusted_reward = (
            reward
            - smoothness_penalty
        )

        self.prev_action = (
            action_val
        )

        return (
            self.to_vector(obs),
            adjusted_reward,
            terminated,
            truncated,
            info,
        )


def as_policy(
    model,
    deterministic=True,
    vec_normalize=None,
):
    def policy(obs):
        vec = GlucoEnv.to_vector(
            obs
        )

        if vec_normalize is not None:
            vec = (
                vec_normalize
                .normalize_obs(vec)
            )

        action, _ = model.predict(
            vec,
            deterministic=deterministic,
        )

        return GlucoEnv.to_basal(
            obs["basal_ss"],
            action,
        )

    return policy