import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from glucoframe.gym_env import GlucoEnv, as_policy


def days(env, n, seed=None):
    out = [env.reset(seed=seed)[1]["seed"]]
    return out + [env.reset()[1]["seed"] for _ in range(n - 1)]


def test_every_reset_is_a_new_day():
    env = GlucoEnv(seed=1, hours=1)
    drawn = days(env, 5)
    assert len(set(drawn)) > 1                 # nem ugyanaz a nap ismétlődik
    assert all(0 <= d < 100 for d in drawn)


def test_same_seed_same_sequence_of_days():
    a, b = GlucoEnv(seed=7, hours=1), GlucoEnv(seed=7, hours=1)
    first = days(a, 4)
    assert first == days(b, 4)
    assert first == days(a, 4, seed=7)         # reset(seed=...) újraindítja a sorozatot


def test_unseeded_envs_do_not_share_a_sequence():
    # párhuzamos enveknél (alapértelmezett konstruktor) nem játszhatja mind ugyanazt
    assert days(GlucoEnv(hours=1), 6) != days(GlucoEnv(hours=1), 6)


def test_as_policy_applies_vec_normalize():
    class FakeNorm:
        def normalize_obs(self, vec):
            return vec * 0 + 7

    class FakeModel:
        def predict(self, vec, deterministic=True):
            assert (vec == 7).all()
            return np.zeros(1, dtype=np.float32), None

    env = GlucoEnv(hours=1, control="basal")
    env.reset()
    obs = env.session.observation()
    assert as_policy(FakeModel(), vec_normalize=FakeNorm())(obs) == pytest.approx(obs["basal_ss"])


def test_fixed_day_pool_and_patient_pool():
    env = GlucoEnv(seed_pool=[3], hours=1)
    o1, _ = env.reset()
    o2, _ = env.reset()
    assert np.array_equal(o1, o2)
    env = GlucoEnv(patients=["adult#001", "adult#002"], seed=0, hours=1)
    assert {env.reset()[1]["patient"] for _ in range(8)} == {"adult#001", "adult#002"}


def test_reserved_test_seeds_are_rejected():
    with pytest.raises(ValueError):
        GlucoEnv(seed_pool=[5, 100])
    with pytest.raises(ValueError):
        GlucoEnv(patient="adult#099")


def test_passes_gymnasium_checker():
    check_env(GlucoEnv(hours=1), skip_render_check=True)


def test_as_policy_maps_action_to_relative_basal():
    class FakeModel:
        def __init__(self, a):
            self.a = a

        def predict(self, vec, deterministic=True):
            assert vec.shape == (24,)
            return np.array([self.a], dtype=np.float32), None

    env = GlucoEnv(hours=1, control="basal")
    env.reset()
    obs = env.session.observation()
    assert as_policy(FakeModel(0.0))(obs) == pytest.approx(obs["basal_ss"])
    assert as_policy(FakeModel(1.0))(obs) == pytest.approx(3 * obs["basal_ss"])
    assert as_policy(FakeModel(-5.0))(obs) == pytest.approx(obs["basal_ss"] / 3)   # levágva


def test_bolus_action_mapping():
    class FakeModel:
        def __init__(self, a):
            self.a = a

        def predict(self, vec, deterministic=True):
            return np.array([self.a], dtype=np.float32), None

    env = GlucoEnv(patient="adult#001", hours=1)     # alapértelmezés: bólus
    env.reset()
    obs = env.session.observation()
    assert obs["control"] == "bolus"
    assert as_policy(FakeModel(1.0))(obs) == pytest.approx(15 / 10)   # 15 g bólusa, CR = 10
    assert as_policy(FakeModel(0.5))(obs) == pytest.approx(0.75)
    assert as_policy(FakeModel(0.0))(obs) == 0.0                       # a <= 0: nincs bólus
    assert as_policy(FakeModel(-1.0))(obs) == 0.0
    env.step(np.array([1.0], dtype=np.float32))
    assert env.session.history()["bolus"].iloc[-1] == pytest.approx(1.5)
