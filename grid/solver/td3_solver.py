import os
from datetime import datetime

import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.logger import HParam
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from torch import nn

from grid.rl import CustomEvalCallback
from grid.rl.grid_env import GridEnvSB3
from grid.rl_data_mapper import RLDataMapper

# --- Project root ---
project_root = r"C:\Users\burgaud\Documents\gridsim"

# --- Paramètres modifiables de TD3 ---
td3_params = {
    "policy":              "MlpPolicy",
    "env_name":            "microgrid_td3",
    "verbose":             1,
    "device":              "cuda" if torch.cuda.is_available() else "cpu",
    "tensorboard_log":     os.path.join(project_root, "runs"),
    "save_model_path":     os.path.join(project_root, "models", "microgrid_td3"),
    # Network / policy
    "policy_kwargs":       dict(
        net_arch=[256, 256, 256],
        activation_fn=nn.ReLU
    ),
    # Optimisation / training
    "lr":                  1e-4,
    "batch_size":          256,
    "tau":                 1e-4,
    "gamma":               0.99,
    "train_freq":          1,
    "gradient_steps":      2,
    # TD3-specific
    "action_noise_std":    0.1,  # écart-type pour NormalActionNoise
    "policy_delay":        2,  # update policy every n steps
    "target_policy_noise": 0.2,  # noise added to target policy
    "target_noise_clip":   0.4,  # clip du bruit cible
    # Evaluation / training length
    "eval_freq":           1439 * 2,
    "total_timesteps":     1439 * 365 * 3 * 3,
    "learning_starts":     1439 * 0,
}


def train_sb3_td3(data: dict[datetime, RLDataMapper]):
    # --- Environnements ---
    env = GridEnvSB3(data, training_mode=True)
    eval_env = Monitor(GridEnvSB3(data, training_mode=False))

    # --- Normal Action Noise ---
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=td3_params["action_noise_std"] * np.ones(n_actions)
    )

    # --- Generate dynamic run name ---
    current_time = datetime.now().strftime("%d-%m-%Y_%H-%M")
    run_name = f"{td3_params['env_name']}_{current_time}"

    # --- Modèle TD3 SB3 ---
    model = TD3(
        policy=td3_params["policy"],
        env=env,
        verbose=td3_params["verbose"],
        device=td3_params["device"],
        tensorboard_log=td3_params["tensorboard_log"],
        batch_size=td3_params["batch_size"],
        tau=td3_params["tau"],
        gamma=td3_params["gamma"],
        train_freq=td3_params["train_freq"],
        gradient_steps=td3_params["gradient_steps"],
        policy_delay=td3_params["policy_delay"],
        target_policy_noise=td3_params["target_policy_noise"],
        target_noise_clip=td3_params["target_noise_clip"],
        action_noise=action_noise,
        learning_starts=td3_params["learning_starts"],
        policy_kwargs=td3_params["policy_kwargs"],
        learning_rate=td3_params["lr"],
    )

    # --- Callback d'évaluation ---
    callback = CustomEvalCallback(
        eval_env,
        data,
        n_eval_episodes=5,
        eval_freq=td3_params["eval_freq"],
        best_model_save_path=td3_params["save_model_path"],
        verbose=td3_params["verbose"],
    )

    # --- Entraînement ---
    model.learn(total_timesteps=td3_params["total_timesteps"], callback=callback, log_interval=1, tb_log_name=run_name)

    # --- HParam Logging ---
    hparam_dict_clean = {}
    for k, v in td3_params.items():
        if isinstance(v, (int, float, str, bool)):
            hparam_dict_clean[k] = v
        else:
            hparam_dict_clean[k] = str(v)

    hparam = HParam(
        hparam_dict=hparam_dict_clean,
        metric_dict={"test": 1}  # au moins un metric requis
    )
    model.logger.record("hparam", hparam, exclude=("stdout", "log", "csv", "json"))
    model.dump_logs()

    # --- Sauvegarde finale ---
    os.makedirs(td3_params["save_model_path"], exist_ok=True)
    model.save(os.path.join(td3_params["save_model_path"], td3_params["env_name"] + "_final"))

    env.close()
    eval_env.close()
    print("| Training finished and model saved.")
