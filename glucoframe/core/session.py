import math
from datetime import datetime
from functools import lru_cache

import pandas as pd
from simglucose.actuator.pump import InsulinPump
from simglucose.controller.base import Action
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.scenario_gen import RandomScenario

from .metrics import glucose_metrics
from .rewards import REWARDS

HISTORY_LEN = 20          # 20 x 3 perc = 1 óra CGM-előzmény
IOB_WINDOW_MIN = 240      # aktív inzulin: lineáris lecsengés 4 óra alatt
MAX_BASAL_FACTOR = 5.0    # biztonsági plafon: a nyugalmi bázis 5-szöröse
SAFETY_FORECAST_MIN = 30  # ennyi percre előre becsül a biztonsági réteg
SAFETY_BG_LIMIT = 80      # mg/dL: ha az előrejelzés ez alá esik, bázis leáll
RESERVED_SEEDS = (100, 101, 102)   # a közös tesztkészlet seedjei: tanításra tilos
BASAL_RANGE = 3.0         # tanulható tartomány: basal_ss/3 ... 3*basal_ss
START_TIME = datetime(2026, 1, 1, 0, 0, 0)   # mindig éjfél (RandomScenario miatt)

PATIENTS = [f"{g}#{i:03d}" for g in ("adolescent", "adult", "child") for i in range(1, 11)]

@lru_cache(maxsize=None)
def patient_weight(patient):
    p = BBController().patient_params
    return float(
        p[p.Name == patient].iloc[0].BW
    )


def snap_meals(meals):
    by_minute = {}

    for hour, grams in meals:
        minute = int(
            round(float(hour) * 60)
        )

        by_minute[minute] = (
            by_minute.get(minute, 0.0)
            + float(grams)
        )

    snapped = [
        (minute / 60.0, grams)
        for minute, grams
        in sorted(by_minute.items())
    ]

    return snapped or [(0.0, 0.0)]

class SimSession:
    """Egy virtuális beteg egy epizódja: reset() + step(basal)."""

    def __init__(self, patient, seed=0, hours=24, meals=None,
                 reward="risk_diff", safety=True, hybrid_bolus=True):
        if patient not in PATIENTS:
            raise ValueError(f"Ismeretlen beteg: {patient}")
        if meals is not None:   # [(óra, gramm), ...] -> saját forgatókönyv ([] = koplalás)
            scenario = CustomScenario(
            start_time=START_TIME,
            scenario=snap_meals(meals),
        )
        else:                   # véletlen napi étkezések, seedelve
            scenario = RandomScenario(start_time=START_TIME, seed=seed)
        self.env = T1DSimEnv(
            patient=T1DPatient.withName(patient),
            sensor=CGMSensor.withName("Dexcom", seed=seed),
            pump=InsulinPump.withName("Insulet"),
            scenario=scenario,
        )
        self.patient = patient
        self.max_steps = int(hours * 60 / self.env.sensor.sample_time)
        self.reward_fun = REWARDS[reward]
        self.safety = safety
        self.hybrid_bolus = hybrid_bolus
        self.bb = BBController()
        self.basal_ss = self._steady_state_basal()
        self.reset()

    def _steady_state_basal(self):
        p = self.bb.patient_params
        row = p[p.Name == self.patient].iloc[0]
        return float(row.u2ss * row.BW / 6000)   # U/min

    def reset(self):
        step = self.env.reset()
        self.t = 0
        self.done = False
        self.last_step = step
        self.cgm_hist = [step.observation.CGM]
        # U / lépés. A beteg nyugalmi állapotból indul, ezért az előzmény is nyugalmi
        # bázissal van feltöltve: az IOB így nem kúszik fel 0-ról az első 4 órában.
        per_step = self.basal_ss * self.env.sample_time
        self.insulin_hist = [per_step] * int(IOB_WINDOW_MIN / self.env.sample_time)
        self.log = []
        return self.observation()

    def _iob(self):
        dt = self.env.sample_time
        iob = 0.0
        for i, units in enumerate(reversed(self.insulin_hist)):
            age = (i + 1) * dt
            if age >= IOB_WINDOW_MIN:
                break
            iob += units * (1 - age / IOB_WINDOW_MIN)
        return iob

    def observation(self):
        """Az aktuális megfigyelés (lépés nélkül is lekérdezhető)."""
        hist = self.cgm_hist[-HISTORY_LEN:]
        hist = [hist[0]] * (HISTORY_LEN - len(hist)) + hist   # elején kitöltés
        info = self.last_step.info
        return {
            "cgm_history": [float(x) for x in hist],
            "iob": float(self._iob()),
            "cho": float(info.get("meal", 0.0) * self.env.sample_time),  # g ebben a lépésben
            "minute_of_day": int(self.env.time.hour * 60 + self.env.time.minute),
            "basal_ss": self.basal_ss,
        }

    def _safety(self, basal):
        triggered = False
        basal = min(basal, MAX_BASAL_FACTOR * self.basal_ss)
        # Kétpontos meredekség. Mérve (2026-10): 4-6 pontos simítás nem csökkenti a
        # leállások számát, mert azok nem zajból, hanem valódi étkezés utáni esésből jönnek.
        if len(self.cgm_hist) >= 2:
            slope = (self.cgm_hist[-1] - self.cgm_hist[-2]) / self.env.sample_time
            if self.cgm_hist[-1] + slope * SAFETY_FORECAST_MIN < SAFETY_BG_LIMIT:   # lineáris előrejelzés
                basal, triggered = 0.0, True
        return basal, triggered

    def step(self, basal, bolus=None):
        """Egy szimulációs lépés.

        basal: U/perc.
        bolus:
          - None: a régi működés marad; hybrid_bolus=True esetén a BBController számolja.
          - szám: külső controller által megadott bolus-ráta U/percben. Ilyenkor az
            automatikus bolus nem fut le.

        Visszaad: (obs, reward, terminated, truncated, info).
        """
        if self.done:   # az időkorlát közös szabály: a mérőszámok csak így összevethetők
            raise RuntimeError("Az epizód véget ért, előbb reset() kell")

        basal = float(basal)
        if not math.isfinite(basal):   # hibás policy ne tűnjön el csendben
            raise ValueError(f"A bázis nem véges szám: {basal}")
        requested_basal = max(0.0, basal)   # a pumpa sem tud negatívat adni
        basal = requested_basal

        prev = self.last_step
        if bolus is None:
            bolus_rate = 0.0
            if self.hybrid_bolus:   # régi működés: automatikus étkezési bolus
                bolus_rate = self.bb.policy(
                    prev.observation, prev.reward, prev.done, **prev.info
                ).bolus
            bolus_source = "auto" if self.hybrid_bolus else "none"
        else:
            bolus_rate = float(bolus)
            if not math.isfinite(bolus_rate):
                raise ValueError(f"A bolus nem véges szám: {bolus_rate}")
            bolus_rate = max(0.0, bolus_rate)
            bolus_source = "external"

        triggered = False
        if self.safety:
            basal, triggered = self._safety(basal)

        step = self.env.step(
            Action(basal=basal, bolus=bolus_rate),
            reward_fun=self.reward_fun,
        )
        self.t += 1
        self.last_step = step
        self.cgm_hist.append(step.observation.CGM)

        basal_units = basal * self.env.sample_time
        bolus_units = bolus_rate * self.env.sample_time
        self.insulin_hist.append(basal_units + bolus_units)

        self.log.append({
            "time": step.info["time"].isoformat(), "bg": step.info["bg"],
            "cgm": step.observation.CGM, "cho": step.info["meal"] * self.env.sample_time,
            "basal": basal, "requested_basal": requested_basal,
            "bolus": bolus_units, "bolus_rate": bolus_rate, "bolus_source": bolus_source,
            "reward": step.reward, "risk": step.info["risk"],
            "safety_triggered": triggered, "iob": self._iob(),
        })

        terminated = bool(step.done)
        truncated = self.t >= self.max_steps
        self.done = terminated or truncated
        info = {
            "bg": step.info["bg"],
            "time": step.info["time"].isoformat(),
            "safety_triggered": triggered,
            "basal": basal,
            "bolus": bolus_units,
            "bolus_source": bolus_source,
        }
        return self.observation(), float(step.reward), terminated, truncated, info

    def history(self):
        return pd.DataFrame(self.log)

    def metrics(self):
        return glucose_metrics([row["bg"] for row in self.log])


def run_episode(session, policy, decision_every=1):
    """Egy teljes epizód: policy(obs) -> bázis (U/perc).

    decision_every: ennyi lépésenként dönt újra a policy (pl. LLM: 10 = 30 perc),
    közben az utolsó bázist tartja.
    """
    obs = session.reset()
    basal = None
    while True:
        if session.t % decision_every == 0:
            basal = policy(obs)
        obs, _, terminated, truncated, _ = session.step(basal)
        if terminated or truncated:
            return
