"""
Simulates training days on the glucoframe SimSession and saves one gzip CSV per day.

build_day_tasks() creates the list of (patient, day) jobs, run_day_tasks() runs them in parallel
and yields one DayResult per finished day. Days that already have a file are skipped, so an
interrupted run can be restarted. Every (patient, day) gets its own seed: no two days share meals,
sensor noise or basal sequence. Basal comes from ExplorePolicy (random, piecewise constant).
"""
from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from DL.config import RESERVED_SEEDS

HOLD_LENGTHS_STEPS: tuple[int, ...] = (10, 20, 40, 60)  # 30 min, 1 h, 2 h, 3 h
HOLD_PROBABILITIES: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)
PROBABILITY_SUSPEND: float = 0.05
PROBABILITY_STEADY: float = 0.20
MAX_BASAL_MULTIPLIER: float = 3.0
SEED_STRIDE_PER_PATIENT: int = 10_000


@dataclass(frozen=True)
class DayTask:
    patient: str
    patient_index: int
    seed: int
    safety_on: bool
    hours: float
    output_dir: Path

    @property
    def output_file(self) -> Path:
        file_name = f"{self.patient.replace('#', '_')}_{self.seed}.csv.gz"
        return self.output_dir / file_name


@dataclass(frozen=True)
class DayResult:
    file_name: str
    skipped: bool


class ExplorePolicy:
    """Holds a random basal multiplier for a random number of steps, then draws a new one."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.steps_left = 0
        self.multiplier = 1.0

    def __call__(self, observation: dict) -> float:
        if self.steps_left == 0:
            self.steps_left = int(self.rng.choice(HOLD_LENGTHS_STEPS, p=HOLD_PROBABILITIES))
            self.multiplier = self.draw_multiplier()
        self.steps_left -= 1
        return observation["basal_ss"] * self.multiplier

    def draw_multiplier(self) -> float:
        roll = self.rng.random()
        if roll < PROBABILITY_SUSPEND:
            return 0.0
        if roll < PROBABILITY_SUSPEND + PROBABILITY_STEADY:
            return 1.0
        exponent = self.rng.uniform(-1, 1)
        return float(MAX_BASAL_MULTIPLIER ** exponent)  # log-uniform in [1/3, 3]


def day_seed(patient_index: int, day: int, start_seed: int) -> int:
    seed = start_seed + patient_index * SEED_STRIDE_PER_PATIENT + day
    if seed in RESERVED_SEEDS:
        raise ValueError(f"Seed {seed} is reserved for the framework test set")
    return seed


def build_day_tasks(patients: list[str], days_per_patient: int, start_seed: int,
                    safety_fraction: float, hours: float, output_dir: Path) -> list[DayTask]:
    from glucoframe.core.session import PATIENTS

    tasks: list[DayTask] = []
    for patient in patients:
        if patient not in PATIENTS:
            raise ValueError(f"Unknown patient: {patient}")
        patient_index = PATIENTS.index(patient)
        safety_rng = np.random.default_rng([patient_index, 7])
        for day in range(days_per_patient):
            safety_on = bool(safety_rng.random() < safety_fraction)
            task = DayTask(
                patient=patient,
                patient_index=patient_index,
                seed=day_seed(patient_index, day, start_seed),
                safety_on=safety_on,
                hours=hours,
                output_dir=output_dir,
            )
            tasks.append(task)
    return tasks


def simulate_day(task: DayTask) -> DayResult:
    """Runs in a worker process."""
    warnings.filterwarnings("ignore")
    from glucoframe.core.session import SimSession, run_episode

    if task.output_file.exists():
        return DayResult(task.output_file.name, skipped=True)

    rng = np.random.default_rng([task.seed, task.patient_index, 2026])
    session = SimSession(task.patient, seed=task.seed, hours=task.hours, safety=task.safety_on)
    run_episode(session, ExplorePolicy(rng))

    log = session.history()
    log["basal_ss"] = session.basal_ss
    log["basal_mult"] = log["basal"] / session.basal_ss
    log["patient"] = task.patient
    log["seed"] = task.seed
    log["safety_on"] = task.safety_on
    log["terminated_early"] = len(log) < session.max_steps

    # Write to a temp file first, so an interrupted run never leaves a half-written day.
    temp_file = task.output_file.with_name(task.output_file.name + ".tmp")
    log.to_csv(temp_file, index=False, compression="gzip")
    os.replace(temp_file, task.output_file)
    return DayResult(task.output_file.name, skipped=False)


def run_day_tasks(tasks: list[DayTask], workers: int) -> Iterator[DayResult]:
    if workers == 1:
        for task in tasks:
            yield simulate_day(task)
        return
    with Pool(workers) as pool:
        for result in pool.imap_unordered(simulate_day, tasks, chunksize=1):
            yield result
