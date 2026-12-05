import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
RESERVED_SEEDS = (100, 101, 102)

HOLD_LENGTHS_STEPS = (10, 20, 40, 60)
HOLD_PROBABILITIES = (0.25, 0.25, 0.25, 0.25)
PROBABILITY_SUSPEND = 0.05
PROBABILITY_STEADY = 0.20
MAX_BASAL_MULTIPLIER = 3.0
SEED_STRIDE_PER_PATIENT = 10000


class ExplorePolicy:
    def __init__(self, rng):
        self.rng = rng
        self.stepsLeft = 0
        self.multiplier = 1.0

    def __call__(self, observation):
        if self.stepsLeft == 0:
            self.stepsLeft = int(self.rng.choice(HOLD_LENGTHS_STEPS, p=HOLD_PROBABILITIES))
            self.multiplier = self.draw_multiplier()
        self.stepsLeft = self.stepsLeft - 1
        return observation["basal_ss"] * self.multiplier

    def draw_multiplier(self):
        roll = self.rng.random()
        if roll < PROBABILITY_SUSPEND:
            return 0.0
        if roll < PROBABILITY_SUSPEND + PROBABILITY_STEADY:
            return 1.0
        exponent = self.rng.uniform(-1, 1)
        return float(MAX_BASAL_MULTIPLIER ** exponent)


def day_seed(patientIndex, day, startSeed):
    seed = startSeed + patientIndex * SEED_STRIDE_PER_PATIENT + day
    if seed in RESERVED_SEEDS:
        raise ValueError("Seed " + str(seed) + " is reserved for the framework test set")
    return seed


def day_file(outputDir, patient, seed):
    return os.path.join(outputDir, patient.replace("#", "_") + "_" + str(seed) + ".csv.gz")


def build_tasks(patients, daysPerPatient, startSeed, safetyFraction, hours, outputDir):
    from glucoframe.core.session import PATIENTS

    tasks = []
    for patient in patients:
        if patient not in PATIENTS:
            raise ValueError("Unknown patient: " + patient)
        patientIndex = PATIENTS.index(patient)
        safetyRng = np.random.default_rng([patientIndex, 7])
        for day in range(daysPerPatient):
            safetyOn = bool(safetyRng.random() < safetyFraction)
            seed = day_seed(patientIndex, day, startSeed)
            tasks.append((patient, patientIndex, seed, safetyOn, hours, outputDir))
    return tasks


def simulate_day(task):
    warnings.filterwarnings("ignore")
    from glucoframe.core.session import SimSession, run_episode

    patient, patientIndex, seed, safetyOn, hours, outputDir = task
    outputFile = day_file(outputDir, patient, seed)
    if os.path.exists(outputFile):
        return False

    rng = np.random.default_rng([seed, patientIndex, 2026])
    session = SimSession(patient, seed=seed, hours=hours, safety=safetyOn)
    run_episode(session, ExplorePolicy(rng))

    log = session.history()
    log["basal_ss"] = session.basal_ss
    log["basal_mult"] = log["basal"] / session.basal_ss
    log["patient"] = patient
    log["seed"] = seed
    log["safety_on"] = safetyOn
    log["terminated_early"] = len(log) < session.max_steps

    tempFile = outputFile + ".tmp"
    log.to_csv(tempFile, index=False, compression="gzip")
    os.replace(tempFile, outputFile)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patients", nargs="+", default=["adult#" + str(number).zfill(3) for number in range(1, 11)])
    parser.add_argument("--days", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--safety-fraction", type=float, default=0.5)
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output", default=RAW_DIR)
    arguments = parser.parse_args()

    os.makedirs(arguments.output, exist_ok=True)
    tasks = build_tasks(arguments.patients, arguments.days, arguments.start_seed,
                        arguments.safety_fraction, arguments.hours, arguments.output)
    print(len(tasks), "days on", arguments.workers, "workers ->", arguments.output)

    startTime = time.time()
    finished = 0
    new = 0
    with Pool(arguments.workers) as pool:
        for created in pool.imap_unordered(simulate_day, tasks, chunksize=1):
            finished = finished + 1
            if created:
                new = new + 1
            if finished % 10 == 0 or finished == len(tasks):
                minutes = (time.time() - startTime) / 60
                print(" ", finished, "/", len(tasks), "done,", new, "new,", round(minutes, 1), "min", flush=True)
    print("Done:", new, "new days,", finished - new, "already existed")


if __name__ == "__main__":
    main()
