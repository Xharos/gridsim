import os
from datetime import datetime

import numpy as np
import torch
from stable_baselines3 import DDPG
from stable_baselines3.common.logger import HParam
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from torch import nn

from grid.rl import CustomEvalCallback
from grid.rl.grid_env import GridEnvSB3
from grid.rl_data_mapper import RLDataMapper

# --- Project root ---
project_root = r"C:\Users\burgaud\Documents\gridsim"

# --- Paramètres modifiables de DDPG ---
ddpg_params = {
    "policy":          "MlpPolicy",
    "env_name":        "microgrid_ddpg",
    "verbose":         1,
    "device":          "cuda" if torch.cuda.is_available() else "cpu",
    "tensorboard_log": os.path.join(project_root, "runs"),  # absolute path for logs
    "save_model_path": os.path.join(project_root, "models", "microgrid_ddpg"),  # absolute path for saved models

    # Network / policy : architecture séparée acteur (pi) et critique (qf)
    "policy_kwargs":   dict(
        net_arch=dict(
            pi=[256, 256, 256],  # acteur 512 256 256
            qf=[512, 256, 256]  # critique 512 512 256
        ),
        activation_fn=nn.ReLU,
        optimizer_class=torch.optim.Adam,
    ),

    # Noise / exploration (toujours OU)
    "noise_std":       0.15,  # .15
    "theta":           0.15,

    # Optimisation / training
    "lr":              1e-4,  # 1e-4
    "batch_size":      256,  # 512
    "tau":             5e-4,  # 1e-3
    "gamma":           0.99,  # 0.99
    "train_freq":      1,
    "gradient_steps":  1,

    # Evaluation / training length
    "eval_freq":       1439 * 2,
    "total_timesteps": 1439 * 365 * 3 * 3,
    "learning_starts": 1439 * 2,
    "buffer_size":     1439 * 365 * 3,
}


def train_sb3_ddpg(data: dict[datetime, RLDataMapper]):
    # --- Environnements ---
    env = GridEnvSB3(data, True)
    eval_env = Monitor(GridEnvSB3(data, training_mode=False))

    # --- Ornstein-Uhlenbeck Action Noise ---
    n_actions = env.action_space.shape[0]
    action_noise = OrnsteinUhlenbeckActionNoise(
        mean=np.zeros(n_actions),
        sigma=ddpg_params["noise_std"] * np.ones(n_actions),
        theta=ddpg_params["theta"],
    )

    # --- Generate dynamic run name ---
    current_time = datetime.now().strftime("%d-%m-%Y_%H-%M")
    run_name = f"{ddpg_params['env_name']}_{current_time}"

    # --- Modèle DDPG SB3 ---
    model = DDPG(
        policy=ddpg_params["policy"],
        env=env,
        action_noise=action_noise,
        verbose=ddpg_params["verbose"],
        device=ddpg_params["device"],
        tensorboard_log=ddpg_params["tensorboard_log"],
        batch_size=ddpg_params["batch_size"],
        tau=ddpg_params["tau"],
        gamma=ddpg_params["gamma"],
        train_freq=ddpg_params["train_freq"],
        gradient_steps=ddpg_params["gradient_steps"],
        policy_kwargs=ddpg_params["policy_kwargs"],
        learning_starts=ddpg_params["learning_starts"],
        learning_rate=ddpg_params["lr"],
        buffer_size=ddpg_params["buffer_size"],
    )

    callback = CustomEvalCallback(
        eval_env,
        data,
        n_eval_episodes=5,
        eval_freq=ddpg_params["eval_freq"],
        best_model_save_path=ddpg_params["save_model_path"],
        verbose=ddpg_params["verbose"],
    )

    # --- Entraînement ---
    model.learn(total_timesteps=ddpg_params["total_timesteps"], callback=callback, log_interval=1, tb_log_name=run_name)

    hparam_dict_clean = {}
    for k, v in ddpg_params.items():
        if isinstance(v, (int, float, str, bool)):
            hparam_dict_clean[k] = v
        else:
            hparam_dict_clean[k] = str(v)
    hparam = HParam(
        hparam_dict=hparam_dict_clean,
        metric_dict={
            "test": 1,  # must have at least one metric
        }
    )

    model.logger.record("hparam", hparam, exclude=("stdout", "log", "csv", "json"))
    model.dump_logs()

    # --- Sauvegarde finale ---
    os.makedirs(ddpg_params["save_model_path"], exist_ok=True)
    model.save(os.path.join(ddpg_params["save_model_path"], ddpg_params["env_name"] + "_final"))
    env.close()
    eval_env.close()
    print("| Training finished and model saved.")
