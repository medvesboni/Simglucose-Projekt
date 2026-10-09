from datetime import datetime

from simglucose.actuator.pump import InsulinPump
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario_gen import RandomScenario

env = T1DSimEnv(
    patient=T1DPatient.withName("adult#001"),
    sensor=CGMSensor.withName("Dexcom", seed=1),
    pump=InsulinPump.withName("Insulet"),
    scenario=RandomScenario(start_time=datetime(2026, 1, 1), seed=1),
)
ctrl = BBController()

step = env.reset()
print("mintavételi idő:", env.sample_time, "perc")
for _ in range(480):                       # 480 x 3 perc = 1 nap
    action = ctrl.policy(step.observation, step.reward, step.done, **step.info)
    step = env.step(action)

df = env.show_history()
print(df[["BG", "CGM", "CHO", "insulin"]].describe().round(2))
print("TIR %:", round(((df.BG >= 70) & (df.BG <= 180)).mean() * 100, 1))
