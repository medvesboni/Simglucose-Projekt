import numpy as np
import pytest

from glucoframe.core.session import SimSession
from glucoframe.core.rewards import (bump_reward, bump_hypo_pen, tir_reward)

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
    )

    assert env.to_bolus_units(
        np.array([-1.0])
    ) == pytest.approx(0.0)

    assert env.to_bolus_units(
        np.array([-0.5])
    ) == pytest.approx(1.25)

    assert env.to_bolus_units(
        np.array([0.0])
    ) == pytest.approx(2.5)

    assert env.to_bolus_units(
        np.array([0.5])
    ) == pytest.approx(3.75)

    assert env.to_bolus_units(
        np.array([1.0])
    ) == pytest.approx(5.0)
    assert env.action_space.low[0] == pytest.approx(-1.0)
    assert env.action_space.high[0] == pytest.approx(1.0)

def test_three_day_session_has_1440_steps_when_not_physically_terminated():
    # A session time-limitje 72 óránál 1440 step. Nem futtatjuk végig, csak a limitet ellenőrizzük.
    s = SimSession("adult#001", seed=0, hours=72)
    assert s.max_steps == 1440

def test_meal_window_last_hour():
    env = BolusGlucoEnv(
        hours=1,
        max_bolus_units=5.0,
        meal_window_min=60.0,
    )
    env.reset()

    # Kezdetben nem volt étkezés.
    assert not env._meal_in_recent_window()

    # Most volt CHO.
    env.session.log.append({"cho": 15.0})
    assert env._meal_in_recent_window()

    # 20 új 3 perces step = 60 perc telt el CHO nélkül.
    env.session.log.extend(
        {"cho": 0.0}
        for _ in range(20)
    )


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


def test_bolus_window_cap():
    env = BolusGlucoEnv(
        hours=1,
        max_bolus_units=5.0,
        meal_window_min=60.0,
    )

    env.reset()

    env.session.log.append({
        "cho": 10.0,
        "bolus": 3.5,
    })

    assert env._bolus_in_recent_window() == pytest.approx(3.5)

    remaining = (
        env.max_bolus_units
        - env._bolus_in_recent_window()
    )
