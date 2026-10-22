"""
Central settings of the DL part: folder paths, time constants, window sizes, feature lists.
Every other module reads these values from here, so a change here applies to the whole pipeline.
"""
from pathlib import Path

DL_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = DL_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = DL_DIR / "results"
SAVED_MODELS_DIR: Path = DL_DIR / "saved_models"

STEP_MINUTES: int = 3
STEPS_PER_DAY: int = 480

HISTORY_STEPS: int = 20  # 1 h, same length as the framework's obs["cgm_history"]
HORIZON_STEPS: int = 60  # 3 h, because basal insulin acts with a 2-3 h delay

# Only features the policy can also see at run time (from obs or from its own memory).
# Bolus is left out on purpose: it is not in obs, its effect is carried by IOB.
PAST_FEATURES: list[str] = ["cgm", "iob", "cho", "basal_mult", "tod_sin", "tod_cos"]
FUTURE_FEATURES: list[str] = ["basal_mult"]
NORMALIZED_FEATURES: list[str] = ["cgm", "iob", "cho"]

RESERVED_SEEDS: tuple[int, ...] = (100, 101, 102)  # framework test set, never train on these

MODEL_NAMES: tuple[str, ...] = ("mlp", "cnn", "lstm", "gru")  # must match models/registry.py

TARGET_SCALE_MGDL: float = 50.0
BASAL_SS_SCALE: float = 100.0
HYPO_THRESHOLD_MGDL: float = 70.0
EVALUATION_HORIZONS_MINUTES: tuple[int, ...] = (30, 60, 120, 180)
