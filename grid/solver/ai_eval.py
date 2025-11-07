import os
from datetime import datetime

import torch
from stable_baselines3 import DDPG, SAC, TD3

from grid.rl.grid_env import GridEnvSB3
from grid.rl_data_mapper import RLDataMapper
from grid.solver import Algorithms

# racine du projet
project_root = r"C:\Users\burgaud\Documents\gridsim"


def eval_sb3(data: dict[datetime, RLDataMapper], seed: datetime, algo: Algorithms, save_name: str):
    # Vérification CUDA
    if torch.cuda.is_available():
        print(f"| ↪ CUDA disponible: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    else:
        print("| ↪ CUDA non dispo, usage CPU.")

    # Charger l'environnement en mode évaluation
    env = GridEnvSB3(data, training_mode=False)

    # Construire le chemin absolu du modèle
    model_path = os.path.join(project_root, "models", f"microgrid_{algo.alias}", save_name)
    print(f"| ↪ Chargement du modèle depuis {model_path}")

    if algo == Algorithms.AI_DDPG_EVAL:
        model = DDPG.load(
            model_path,
            env=env,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
    elif algo == Algorithms.AI_SAC_EVAL:
        model = SAC.load(
            model_path,
            env=env,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
    elif algo == Algorithms.AI_TD3_EVAL:
        model = TD3.load(
            model_path,
            env=env,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        print("| - Not implemented...")
        exit(1)

    # Reset env
    obs, _ = env.reset(seed=seed)
    done = False
    score = 0

    grid_power, solar_power, wind_power, battery_power, chargers_power, agent_soc, times, lp_soc = [], [], [], [], [], [], [], []

    # Boucle sur une journée
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

        current, _, soc, bat_power = env.state
        times.append(current)
        grid_power.append(data.get(current).charger_power - data.get(current).solar_power - data.get(current).wind_power - bat_power)
        solar_power.append(data.get(current).solar_power)
        wind_power.append(data.get(current).wind_power)
        chargers_power.append(data.get(current).charger_power)
        battery_power.append(bat_power)
        lp_soc.append(data.get(current).battery_soc)
        agent_soc.append(soc)

        score += reward

    env.close()
    print(f"| ↪ Score total pour {algo.alias} : {score:.2f} sur seed {seed}")

    return [times, agent_soc, lp_soc, grid_power, solar_power, wind_power, battery_power, chargers_power]
