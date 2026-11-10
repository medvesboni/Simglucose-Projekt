import pytest

from glucoframe.core.metrics import glucose_metrics
from glucoframe.core.rewards import tir_reward


def test_metrics_on_known_series():
    m = glucose_metrics([50, 60, 70, 100, 110, 120, 150, 180, 200, 260])
    assert m["TIR"] == pytest.approx(60)       # 70..180, a határok beleszámítanak
    assert m["TBR70"] == pytest.approx(20)
    assert m["TBR54"] == pytest.approx(10)
    assert m["TAR180"] == pytest.approx(20)
    assert m["TAR250"] == pytest.approx(10)
    assert m["mean_bg"] == pytest.approx(130)
    assert m["RI"] == pytest.approx(m["LBGI"] + m["HBGI"])


def test_tir_reward_punishes_hypo_harder():
    assert tir_reward([100]) == 1.0
    assert tir_reward([100, 200]) == -1.0
    assert tir_reward([100, 60]) == -3.0
