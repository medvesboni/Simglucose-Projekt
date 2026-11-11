import math
from datetime import datetime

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
# Biztonsági plafon: egy lépés bólusa legfeljebb a napi inzulin (TDI) 50%-a. Mérve (2026-11,
# 130 nap): a standard étkezési bólus egy lépésben legfeljebb a TDI 36%-a, így a baseline-t nem vágja.
MAX_BOLUS_TDI_FRACTION = 0.5
CONTROLS = ("bolus", "basal")   # mit szabályoz a megoldás; a másikat a keretrendszer adja
START_TIME = datetime(2026, 1, 1, 0, 0, 0)   # mindig éjfél (RandomScenario miatt)

PATIENTS = [f"{g}#{i:03d}" for g in ("adolescent", "adult", "child") for i in range(1, 11)]


class SimSession:
    """Egy virtuális beteg egy epizódja: reset() + step(action).

    control="bolus" (alapértelmezés): a megoldás a bólust adja (U ebben a lépésben),
        a keretrendszer a nyugalmi bázist (basal_ss).
    control="basal": a megoldás a bázist adja (U/perc), a keretrendszer az étkezési bólust
        (ha hybrid_bolus=True). Ez volt a 0.1.x működés.
    """

    def __init__(self, patient, seed=0, hours=24, meals=None,
                 reward="risk_diff", safety=True, hybrid_bolus=True, control="bolus"):
        if patient not in PATIENTS:
            raise ValueError(f"Ismeretlen beteg: {patient}")
        if control not in CONTROLS:
            raise ValueError(f"Ismeretlen control: {control}; lehet: {CONTROLS}")
        self.control = control
        if meals is not None:   # [(óra, gramm), ...] -> saját forgatókönyv ([] = koplalás)
            scenario = CustomScenario(start_time=START_TIME, scenario=meals)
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
        q = self.bb.quest
        row = q[q.Name == patient].iloc[0]
        self.carb_ratio = float(row.CR)          # g szénhidrát / U
        self.correction_factor = float(row.CF)   # mg/dL / U
        self.max_bolus = MAX_BOLUS_TDI_FRACTION * float(row.TDI)   # U / lépés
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
        self.last_basal = self.basal_ss   # induláskor nyugalmi bázison, bólus nélkül (mint az IOB-nál)
        self.last_bolus = 0.0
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
            "control": self.control,                       # mit ad vissza a policy
            "carb_ratio": self.carb_ratio,                 # g/U, a pumpa beállítása
            "correction_factor": self.correction_factor,   # mg/dL / U
            # Az előző lépésben ténylegesen beadott inzulin, a biztonsági réteg UTÁN.
            "last_basal": float(self.last_basal),          # U/perc
            "last_bolus": float(self.last_bolus),          # U
        }

    def _forecast_low(self):
        # Kétpontos meredekség. Mérve (2026-10): 4-6 pontos simítás nem csökkenti a
        # leállások számát, mert azok nem zajból, hanem valódi étkezés utáni esésből jönnek.
        if len(self.cgm_hist) < 2:
            return False
        slope = (self.cgm_hist[-1] - self.cgm_hist[-2]) / self.env.sample_time
        return self.cgm_hist[-1] + slope * SAFETY_FORECAST_MIN < SAFETY_BG_LIMIT   # lineáris előrejelzés

    def _safety(self, basal, bolus_units=0.0):
        """Plafonok, és várható hipónál nincs bázis. Bólus U-ban.

        A bólust várható hipónál sem tiltja: mérve (2026-11) a standard étkezési bólus
        letiltása 98,4%-ról 83,1%-ra rontotta a TIR-t, mert az étkezés gyakran még csökkenő
        glükóznál kezdődik, és a kimaradt bólust később senki nem adja be.
        """
        basal = min(basal, MAX_BASAL_FACTOR * self.basal_ss)
        bolus_units = min(bolus_units, self.max_bolus)
        if self._forecast_low():
            return 0.0, bolus_units, True
        return basal, bolus_units, False

    @staticmethod
    def _checked(value, name):
        value = float(value)
        if not math.isfinite(value):   # hibás policy ne tűnjön el csendben
            raise ValueError(f"A {name} nem véges szám: {value}")
        return max(0.0, value)         # a pumpa sem tud negatívat adni

    def step(self, action):
        """action: control="bolus" -> bólus U-ban ebben a lépésben; control="basal" -> bázis U/percben.

        Visszaad: (obs, reward, terminated, truncated, info).
        """
        if self.done:   # az időkorlát közös szabály: a mérőszámok csak így összevethetők
            raise RuntimeError("Az epizód véget ért, előbb reset() kell")
        dt = self.env.sample_time
        triggered = False
        if self.control == "bolus":
            bolus_units = self._checked(action, "bólus")
            basal = self.basal_ss                       # a keretrendszer adja a bázist
            if self.safety:
                basal, bolus_units, triggered = self._safety(basal, bolus_units)
            bolus = bolus_units / dt                    # a szimulátor U/perc sebességet vár
        else:
            basal = self._checked(action, "bázis")
            bolus = 0.0
            if self.hybrid_bolus:   # étkezési bolus a basal-bolus szabályból (U/perc)
                prev = self.last_step
                bolus = self.bb.policy(prev.observation, prev.reward, prev.done, **prev.info).bolus
            if self.safety:     # a keretrendszer bólusához (0.1.x működés) a réteg nem nyúl
                basal, _, triggered = self._safety(basal)
        step = self.env.step(Action(basal=basal, bolus=bolus),
                             reward_fun=self.reward_fun)
        self.t += 1
        self.last_step = step
        self.cgm_hist.append(step.observation.CGM)
        self.last_basal = basal
        self.last_bolus = bolus * dt
        self.insulin_hist.append((basal + bolus) * self.env.sample_time)
        self.log.append({
            "time": step.info["time"].isoformat(), "bg": step.info["bg"],
            "cgm": step.observation.CGM, "cho": step.info["meal"] * self.env.sample_time,
            "basal": basal, "bolus": bolus * self.env.sample_time,
            "reward": step.reward, "risk": step.info["risk"],
            "safety_triggered": triggered, "iob": self._iob(),
        })
        terminated = bool(step.done)
        truncated = self.t >= self.max_steps
        self.done = terminated or truncated
        info = {"bg": step.info["bg"], "time": step.info["time"].isoformat(),
                "safety_triggered": triggered}
        return self.observation(), float(step.reward), terminated, truncated, info

    def history(self):
        return pd.DataFrame(self.log)

    def metrics(self):
        return glucose_metrics([row["bg"] for row in self.log])


def run_episode(session, policy, decision_every=1):
    """Egy teljes epizód: policy(obs) -> akció (bólus U, vagy bázis U/perc, a session.control szerint).

    decision_every: ennyi lépésenként dönt újra a policy (pl. LLM: 10 = 30 perc).
    Közben bázisnál az utolsó értéket tartja, bólusnál 0-t ad (egy bólust nem ismétlünk meg).
    """
    obs = session.reset()
    action = None
    while True:
        if session.t % decision_every == 0:
            action = policy(obs)
        elif session.control == "bolus":
            action = 0.0
        obs, _, terminated, truncated, _ = session.step(action)
        if terminated or truncated:
            return
