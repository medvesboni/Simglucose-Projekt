import numpy as np
import pytest

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from glucoframe.core.session import SimSession
from glucoframe.core.rewards import (bump_reward, bump_hypo_pen, tir_reward, tir_v2_reward)

pytest.importorskip("stable_baselines3")

from gymnasium.utils.env_checker import check_env

# A tesztet projektgyökérből futtatjuk; az rl mappa nincs package-ként telepítve.
#import sys
#from pathlib import Path
#sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))

#from bolus_env import BolusGlucoEnv

from rl.bolus_env import BolusGlucoEnv

def test_external_bolus_disables_auto_bolus_for_that_step():
    s = SimSession("adult#001", seed=0, hours=1, hybrid_bolus=True, safety=False)
    s.reset()
    # Explicit 0 bolus: még hybrid_bolus=True mellett sem fut automatikus bolus ezen a stepen.
    s.step(s.basal_ss, bolus=0.0)
    assert s.history()["bolus_source"].iloc[-1] == "external"
    assert s.history()["bolus"].iloc[-1] == pytest.approx(0.0)


def test_bolus_env_passes_checker():
    check_env(BolusGlucoEnv(hours=1), skip_render_check=True)


def test_bolus_mapping():
    env = BolusGlucoEnv(
        hours=1,
        max_bolus_units=5.0,
        action_power=12.0,
    )

    assert env.to_bolus_units(
        np.array([-1.0])
    ) == pytest.approx(0.0)

    assert env.to_bolus_units(
        np.array([0.0])
    ) == pytest.approx(
        5.0 * (0.5 ** 12)
    )

    assert env.to_bolus_units(
        np.array([0.5])
    ) == pytest.approx(
        5.0 * (0.75 ** 12)
    )

    assert env.to_bolus_units(
        np.array([0.75])
    ) == pytest.approx(
        5.0 * (0.875 ** 12)
    )

    assert env.to_bolus_units(
        np.array([1.0])
    ) == pytest.approx(5.0)

def test_three_day_session_has_1440_steps_when_not_physically_terminated():
    # A session time-limitje 72 óránál 1440 step. Nem futtatjuk végig, csak a limitet ellenőrizzük.
    s = SimSession("adult#001", seed=0, hours=72)
    assert s.max_steps == 1440



def test_bump_reward():
    # Az eredeti bump tartományon kívül mindig 0.
    assert bump_reward([50.0]) == pytest.approx(0.0)
    assert bump_reward([70.0]) == pytest.approx(0.0)
    assert bump_reward([90.0]) == pytest.approx(0.0)

    # Maximum 135 mg/dL-nél: exp(-1).
    assert bump_reward([135.0]) == pytest.approx(np.exp(-1.0))

    # Szimmetrikus 135 körül.
    assert bump_reward([120.0]) == pytest.approx(
        bump_reward([150.0])
    )

    # Középen nagyobb a reward, mint a szélek felé.
    assert bump_reward([135.0]) > bump_reward([120.0])
    assert bump_reward([120.0]) > bump_reward([100.0])

    # A felső határon és felette ismét 0.
    assert bump_reward([180.0]) == pytest.approx(0.0)
    assert bump_reward([250.0]) == pytest.approx(0.0)


def test_bump_hypo_pen_reward():
    # 70 alatt saját hypo penalty.
    assert bump_hypo_pen([50.0]) == pytest.approx(-0.5)
    assert bump_hypo_pen([69.9]) == pytest.approx(-0.5)

    # 70 és 90 között már nincs büntetés,
    # de a bump még nem aktív.
    assert bump_hypo_pen([70.0]) == pytest.approx(0.0)
    assert bump_hypo_pen([80.0]) == pytest.approx(0.0)
    assert bump_hypo_pen([90.0]) == pytest.approx(0.0)

    # A bump tartományban pontosan ugyanaz, mint a sima bump.
    assert bump_hypo_pen([120.0]) == pytest.approx(
        bump_reward([120.0])
    )
    assert bump_hypo_pen([135.0]) == pytest.approx(
        bump_reward([135.0])
    )
    assert bump_hypo_pen([150.0]) == pytest.approx(
        bump_reward([150.0])
    )

    # 180 felett ismét 0.
    assert bump_hypo_pen([180.0]) == pytest.approx(0.0)
    assert bump_hypo_pen([250.0]) == pytest.approx(0.0)

def test_tir_reward():
    assert tir_reward([50.0]) == pytest.approx(-5.0)
    assert tir_reward([59.9]) == pytest.approx(-5.0)

    assert tir_reward([60.0]) == pytest.approx(-3.0)
    assert tir_reward([69.9]) == pytest.approx(-3.0)

    assert tir_reward([70.0]) == pytest.approx(0.0)
    assert tir_reward([79.9]) == pytest.approx(0.0)

    assert tir_reward([80.0]) == pytest.approx(1.0)
    assert tir_reward([120.0]) == pytest.approx(1.0)
    assert tir_reward([140.0]) == pytest.approx(1.0)

    assert tir_reward([140.1]) == pytest.approx(0.0)
    assert tir_reward([180.0]) == pytest.approx(0.0)

    assert tir_reward([180.1]) == pytest.approx(-1.0)
    assert tir_reward([249.9]) == pytest.approx(-1.0)

    assert tir_reward([250.0]) == pytest.approx(-2.0)
    assert tir_reward([350.0]) == pytest.approx(-2.0)


def test_zero_action_gives_tiny_bolus():
    env = BolusGlucoEnv(
        hours=1,
        max_bolus_units=5.0,
        action_power=12.0,
    )

    bolus = env.to_bolus_units(
        np.array([0.0])
    )

    assert bolus == pytest.approx(0.001220703125)
    assert bolus < 0.01

def test_custom_meal_generator_reaches_bolus_env():
    def fake_meals(
        body_weight,
        rng,
    ):
        return [
            (0.5, 25.0),
        ]

    env = BolusGlucoEnv(
        patient="adult#001",
        hours=1,
        seed_pool=[0],
        meal_generator=fake_meals,
    )

    _, info = env.reset(
        seed=123
    )

    assert info["meals"] is not None

    assert len(
        info["meals"]
    ) == 1

    assert info["meals"][0][0] == pytest.approx(
        0.5
    )

    assert info["meals"][0][1] == pytest.approx(
        25.0
    )


def test_bolus_env_works_with_vecnormalize():
    vec_env = DummyVecEnv(
        [
            lambda:
            BolusGlucoEnv(
                hours=1,
                seed_pool=[0],
            )
        ]
    )

    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
    )

    obs = vec_env.reset()

    assert obs.shape == (
        1,
        24,
    )

    assert np.isfinite(
        obs
    ).all()

    vec_env.close()

def test_tir_v2_reward():
    assert tir_v2_reward([40.0]) == pytest.approx(-12.5)
    assert tir_v2_reward([54.0]) == pytest.approx(-9.0)
    assert tir_v2_reward([70.0]) == pytest.approx(3.8)
    assert tir_v2_reward([110.0]) == pytest.approx(5.0)
    assert tir_v2_reward([140.0]) == pytest.approx(4.1)
    assert tir_v2_reward([180.0]) == pytest.approx(2.9)
    assert tir_v2_reward([250.0]) == pytest.approx(-3.5)
    assert tir_v2_reward([400.0]) == pytest.approx(-11.0)
    assert tir_v2_reward([500.0]) == pytest.approx(-15.0)