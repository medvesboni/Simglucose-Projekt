import os
import argparse
from stable_baselines3 import PPO, A2C, SAC, TD3, DDPG
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

# A glucoframe saját értékelőjének importálása a te kódrészleted alapján
from glucoframe import evaluate
from glucoframe.gym_env import GlucoEnv, as_policy

# Az összes futtatható folytonos algoritmus
algorithms = {
    "PPO": PPO,
    "A2C": A2C,
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG
}

VALIDATION_SEEDS = [200, 201, 202]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--envs", type=int, default=1, help="párhuzamos környezetek száma")
    ap.add_argument("--patient", default="adult#001")
    ap.add_argument("--reward", default="tir", choices=["tir", "risk_diff"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="models", help="alap kimeneti mappa a modelleknek")
    a = ap.parse_args()

    # Környezet létrehozása
    env = make_vec_env(GlucoEnv, n_envs=a.envs, seed=a.seed,
                       env_kwargs=dict(patient=a.patient, reward=a.reward),
                       vec_env_cls=SubprocVecEnv if a.envs > 1 else None)

    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Ciklus az összes algoritmuson
    for algo_name, algo_class in algorithms.items():
        print(f"\n========================================")
        print(f" Futtatás alatt: {algo_name}")
        print(f"========================================")

        try:
            algo_lower = algo_name.lower()
            model_out_path = os.path.join(a.out_dir, algo_lower)
            log_dir = os.path.join("logs", algo_lower)
            os.makedirs(log_dir, exist_ok=True)

            # Algoritmus-specifikus biztonságosabb hiperparaméterek (ha szükséges)
            kwargs = {}
            if algo_name in ["SAC", "TD3", "DDPG"]:
                # Off-policy modelleknek gyakran kisebb learning_rate kell a glükóz szimulátorban, 
                # hogy ne robbanjanak fel numerikusan.
                kwargs["learning_rate"] = 3e-4
                kwargs["learning_starts"] = 500  # Várjon gyűjtéssel az elején

            # Modell inicializálása
            model = algo_class(
                "MlpPolicy",
                env,
                seed=a.seed,
                verbose=1,
                tensorboard_log=log_dir,
                **kwargs
            )          
            
            # Tanítás
            print(f"-> {algo_name} tanítása megkezdődött...")
            model.learn(
                total_timesteps=a.steps,
                tb_log_name=f"{algo_lower}_{a.reward}"
            )
            
            # Mentés
            model.save(model_out_path)
            print(f"-> {algo_name} elmentve ide: {model_out_path}.zip")

            # Validáció és értékelés a glucoframe saját evaluate moduljával
            print(f"-> {algo_name} validálása...")
            df = evaluate.evaluate(
                policy=as_policy(model),
                name=algo_lower,
                patients=[a.patient],
                seeds=VALIDATION_SEEDS,
                safety=True,
                decision_every=1
            )

            print(f"\nValidáció ({algo_name} - {a.patient}, seedek {VALIDATION_SEEDS}):")
            summary = df[["TIR", "TBR70", "TBR54", "TAR180", "CV", "RI"]].mean().round(2)
            print(summary)

            validation_path = f"{model_out_path}_validation.csv"
            df.to_csv(validation_path, index=False)
            print(f"Validációs eredmények mentve: {validation_path}")

        except Exception as e:
            print(f"[HIBA] Hiba történt a(z) {algo_name} futtatása vagy értékelése közben:")
            import traceback
            traceback.print_exc()
            continue

    env.close()
    print("\nMinden tesztelési folyamat véget ért.")

if __name__ == "__main__":   
    main()