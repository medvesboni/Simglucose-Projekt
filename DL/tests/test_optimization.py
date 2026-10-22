"""Checks the stage plan and the selection rule of training/optimization.py with fake results."""
from DL.evaluation.metrics import EvaluationResult, HorizonError
from DL.evaluation.run_result import RunResult, result_matches
from DL.training.optimization import SEEDS, pick_best_group, settings_of_group, stage_variants, with_seeds
from DL.training.settings import TrainSettings


def fake_evaluation(rmse_180: float, correct_sign: float) -> EvaluationResult:
    horizons = [HorizonError(minutes=m, rmse=rmse_180 * m / 180, mae=0.0, rmse_meal_free=0.0) for m in (30, 60, 120, 180)]
    return EvaluationResult(horizons=horizons, rmse_whole_trajectory=0.0, hypo_precision=0.0, hypo_recall=0.0,
                            hypo_rate=0.0, basal_effect_mgdl=-10.0, basal_effect_correct_sign=correct_sign,
                            window_count=1)


def fake_result(settings: TrainSettings, rmse_180: float, correct_sign: float = 1.0) -> RunResult:
    evaluation = fake_evaluation(rmse_180, correct_sign)
    return RunResult(name=settings.run_name(), model=settings.model, seed=settings.seed,
                     val=evaluation, test=evaluation, settings=settings.to_dict() | {"backend": "torch"})


def test_stage_1_tries_every_model_with_every_seed():
    runs = with_seeds(stage_variants(1, None, epochs=100))
    assert len(runs) == 4 * len(SEEDS)
    assert len({run.run_name() for run in runs}) == len(runs)


def test_stage_2_builds_on_the_previous_best():
    variants = stage_variants(2, TrainSettings(model="gru"), epochs=50)
    assert {variant.model for variant in variants} == {"gru"}
    assert [variant.run_name() for variant in variants] == ["gru_s0", "gru_huber_s0", "gru_hw3_s0", "gru_static_s0"]


def test_pick_prefers_lower_rmse():
    results = [fake_result(TrainSettings(model="mlp", seed=s), 30.0) for s in SEEDS]
    results += [fake_result(TrainSettings(model="gru", seed=s), 25.0 + s) for s in SEEDS]
    group_name, runs = pick_best_group(results)
    assert group_name == "gru"
    assert len(runs) == len(SEEDS)


def test_pick_excludes_models_that_ignore_basal():
    results = [fake_result(TrainSettings(model="mlp", seed=s), 30.0) for s in SEEDS]
    results += [fake_result(TrainSettings(model="gru", seed=s), 20.0, correct_sign=0.5) for s in SEEDS]
    group_name, _ = pick_best_group(results)
    assert group_name == "mlp"


def test_settings_of_group_drops_seed_and_backend():
    result = fake_result(TrainSettings(model="cnn", seed=2, loss="huber"), 25.0)
    settings = settings_of_group(result)
    assert settings == TrainSettings(model="cnn", seed=0, loss="huber")


def test_a_quick_test_run_does_not_count_as_done(tmp_path):
    quick = TrainSettings(model="mlp", epochs=2)
    fake_result(quick, 30.0).save(tmp_path)
    full = TrainSettings(model="mlp", epochs=100)
    assert result_matches(quick.run_name(), quick.to_dict(), tmp_path)
    assert not result_matches(full.run_name(), full.to_dict(), tmp_path)
