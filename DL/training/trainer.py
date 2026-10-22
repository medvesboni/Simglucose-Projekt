"""
Trains and evaluates one model: train_model(TrainSettings) -> RunResult.
With save=False nothing is written to disk (used by the smoke test in training/optimization.py).

Saves the model to saved_models/<run name>/ (model.keras, config.json for the policy, history.csv)
and the metrics to results/<run name>.json. Model selection uses val; test is stored too, but only
look at it for the final, chosen model.
"""
from __future__ import annotations

import json
import time

from DL.models.backend import select_keras_backend

select_keras_backend()  # must run before keras is imported

import keras  # noqa: E402
import numpy as np  # noqa: E402

from DL.config import SAVED_MODELS_DIR, TARGET_SCALE_MGDL  # noqa: E402
from DL.data_pipeline.dataset import (  # noqa: E402
    ModelInputs, SplitData, keep_fraction_of_days, load_metadata, load_split, make_model_inputs, make_targets)
from DL.evaluation.metrics import evaluate_predictor  # noqa: E402
from DL.evaluation.run_result import RunResult  # noqa: E402
from DL.models.backbone import ModelSettings  # noqa: E402
from DL.models.registry import DEFAULT_ENCODER_UNITS, build_model  # noqa: E402
from DL.training.settings import TrainSettings  # noqa: E402

HYPO_WEIGHT_THRESHOLD_MGDL: float = 80.0
HUBER_DELTA: float = 0.5  # in scaled units = 25 mg/dL
PREDICT_BATCH_SIZE: int = 4096


def make_optimizer(settings: TrainSettings) -> keras.optimizers.Optimizer:
    if settings.optimizer == "adam":
        return keras.optimizers.Adam(learning_rate=settings.learning_rate)
    if settings.optimizer == "adamw":
        return keras.optimizers.AdamW(learning_rate=settings.learning_rate, weight_decay=1e-4)
    if settings.optimizer == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=settings.learning_rate)
    if settings.optimizer == "sgd":
        # SGD needs a larger step than the adaptive optimizers.
        return keras.optimizers.SGD(learning_rate=settings.learning_rate * 10, momentum=0.9, nesterov=True)
    raise ValueError(f"Unknown optimizer: {settings.optimizer}")


def make_loss(settings: TrainSettings) -> str | keras.losses.Loss:
    if settings.loss == "mse":
        return "mse"
    if settings.loss == "mae":
        return "mae"
    if settings.loss == "huber":
        return keras.losses.Huber(delta=HUBER_DELTA)
    raise ValueError(f"Unknown loss: {settings.loss}")


def make_sample_weights(train: SplitData, hypo_weight: float) -> np.ndarray | None:
    if hypo_weight <= 0:
        return None
    goes_low = train.y.min(axis=1) < HYPO_WEIGHT_THRESHOLD_MGDL
    weights = 1.0 + hypo_weight * goes_low.astype(np.float32)
    return weights / weights.mean()


def make_callbacks(settings: TrainSettings, history_file: str | None) -> list[keras.callbacks.Callback]:
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=settings.patience, restore_best_weights=True)
    reduce_learning_rate = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=max(2, settings.patience // 3), min_lr=1e-5)
    callbacks = [early_stopping, reduce_learning_rate]
    if history_file is not None:
        callbacks.append(keras.callbacks.CSVLogger(history_file))
    return callbacks


def save_model_files(model: keras.Model, settings: TrainSettings, model_settings: ModelSettings) -> None:
    """config.json holds everything the policy needs to prepare live inputs exactly like training did."""
    run_dir = SAVED_MODELS_DIR / settings.run_name()
    model.save(run_dir / "model.keras")
    metadata = load_metadata()
    policy_config = {
        "model": settings.model,
        "use_static": settings.use_static,
        "history": model_settings.history,
        "horizon": model_settings.horizon,
        "target_scale_mgdl": TARGET_SCALE_MGDL,
        "past_features": metadata["past_features"],
        "norm_stats": metadata["norm_stats"],
        "target": metadata["target"],
    }
    (run_dir / "config.json").write_text(json.dumps(policy_config, indent=2), encoding="utf-8")


def train_model(settings: TrainSettings, save: bool = True) -> RunResult:
    run_name = settings.run_name()
    keras.utils.clear_session()  # several runs in one process (experiments.py)
    keras.utils.set_random_seed(settings.seed)

    train = keep_fraction_of_days(load_split("train"), settings.train_fraction, settings.seed)
    val = load_split("val")
    test = load_split("test")
    train_inputs: ModelInputs = make_model_inputs(train, settings.use_static)
    val_inputs: ModelInputs = make_model_inputs(val, settings.use_static)
    test_inputs: ModelInputs = make_model_inputs(test, settings.use_static)
    train_targets = make_targets(train)
    val_targets = make_targets(val)
    sample_weights = make_sample_weights(train, settings.hypo_weight)

    encoder_units = settings.encoder_units
    if encoder_units <= 0:
        encoder_units = DEFAULT_ENCODER_UNITS[settings.model]
    model_settings = ModelSettings(
        history=train.past.shape[1],
        past_feature_count=train.past.shape[2],
        horizon=train.future.shape[1],
        use_static=settings.use_static,
        encoder_units=encoder_units,
        head_units=settings.head_units,
        dropout=settings.dropout,
    )
    model = build_model(settings.model, model_settings)
    model.compile(optimizer=make_optimizer(settings), loss=make_loss(settings), metrics=["mae"])

    print(f"[{run_name}] backend={keras.backend.backend()}, parameters={model.count_params():,}, "
          f"train={train.day_count()} days / {len(train):,} windows, val={val.day_count()} days")

    history_file = None
    if save:
        run_dir = SAVED_MODELS_DIR / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        history_file = str(run_dir / "history.csv")
    start_time = time.time()
    history = model.fit(
        train_inputs, train_targets,
        sample_weight=sample_weights,
        validation_data=(val_inputs, val_targets),
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        callbacks=make_callbacks(settings, history_file),
        shuffle=True,
        verbose=2,
    )
    train_seconds = time.time() - start_time

    def predict(inputs: ModelInputs) -> np.ndarray:
        return np.asarray(model.predict(inputs, batch_size=PREDICT_BATCH_SIZE, verbose=0))

    result = RunResult(
        name=run_name,
        model=settings.model,
        seed=settings.seed,
        val=evaluate_predictor(predict, val_inputs, val),
        test=evaluate_predictor(predict, test_inputs, test),
        parameter_count=int(model.count_params()),
        train_days=train.day_count(),
        epochs_run=len(history.history["loss"]),
        train_seconds=round(train_seconds, 1),
        settings=settings.to_dict() | {"backend": keras.backend.backend()},
    )
    if save:
        save_model_files(model, settings, model_settings)
        result.save()
    return result
