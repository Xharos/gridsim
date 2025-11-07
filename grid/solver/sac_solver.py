import os
from datetime import datetime

import torch
from imitation.algorithms.bc import BC
from stable_baselines3 import SAC
from stable_baselines3.common.logger import HParam
from stable_baselines3.common.monitor import Monitor
from torch import nn

from grid.rl import CustomEvalCallback
from grid.rl.grid_env import GridEnvSB3
from grid.rl_data_mapper import RLDataMapper

# --- Project root ---
project_root = r"C:\Users\burgaud\Documents\gridsim"

# --- Paramètres modifiables de DDPG ---
sac_params = {
    "policy":                 "MlpPolicy",
    "env_name":               "microgrid_sac",
    "verbose":                1,
    "device":                 "cuda" if torch.cuda.is_available() else "cpu",
    "tensorboard_log":        os.path.join(project_root, "runs"),  # absolute path for logs
    "save_model_path":        os.path.join(project_root, "models", "microgrid_sac"),  # absolute path for saved models

    # Network / policy : architecture séparée acteur (pi) et critique (qf)
    "policy_kwargs":          dict(
        net_arch=[256, 256, 256],
        activation_fn=nn.ReLU
    ),

    # Optimisation / training
    "lr":                     1e-4,  # learning rate pour Adam (actor & critic)
    "batch_size":             256,  # 512
    "tau":                    1e-4,  # 5e-4
    "gamma":                  0.99,  # 0.995
    "train_freq":             1,
    "gradient_steps":         2,  # TODO was 1

    # Entropy (exploration)
    "ent_coef":               "auto",  # ajuste automatiquement la température α
    "target_entropy":         "auto",  # TODO 0.005
    "target_update_interval": 1,

    # Evaluation / training length
    "eval_freq":              1439 * 2,
    "total_timesteps":        1439 * 365 * 3 * 3,
    "buffer_size":            1439 * 365 * 3,
    "learning_starts":        1439 * 0,
}


def train_sb3_sac(data: dict[datetime, RLDataMapper], bc_trainer: BC = None):
    # --- Environnements ---
    env = GridEnvSB3(data, True)
    eval_env = Monitor(GridEnvSB3(data, training_mode=False))

    # --- Generate dynamic run name ---
    current_time = datetime.now().strftime("%d-%m-%Y_%H-%M")
    run_name = f"{sac_params['env_name']}_{current_time}"

    # --- Modèle SAC SB3 ---
    model = SAC(
        policy=sac_params["policy"],
        env=env,
        verbose=sac_params["verbose"],
        device=sac_params["device"],
        tensorboard_log=sac_params["tensorboard_log"],
        batch_size=sac_params["batch_size"],
        tau=sac_params["tau"],
        gamma=sac_params["gamma"],
        train_freq=sac_params["train_freq"],
        gradient_steps=sac_params["gradient_steps"],
        ent_coef=sac_params["ent_coef"],
        target_entropy=sac_params["target_entropy"],
        policy_kwargs=sac_params["policy_kwargs"],
        learning_starts=sac_params["learning_starts"],
        target_update_interval=sac_params["target_update_interval"],
        learning_rate=sac_params["lr"],
        buffer_size=sac_params["buffer_size"],
    )
    if bc_trainer is not None:
        with torch.no_grad():
            bc_layers = list(bc_trainer.policy.mlp_extractor.policy_net)
            sac_layers = list(model.policy.actor.latent_pi)

            # On suppose que la même architecture [256,256,256] est utilisée
            for bc_layer, sac_layer in zip(bc_layers, sac_layers):
                if isinstance(bc_layer, nn.Linear) and isinstance(sac_layer, nn.Linear):
                    sac_layer.weight.data.copy_(bc_layer.weight.data)
                    sac_layer.bias.data.copy_(bc_layer.bias.data)
            print("| BC policy transferred to SAC actor latent_pi")

    callback = CustomEvalCallback(
        eval_env,
        data=data,
        n_eval_episodes=5,
        eval_freq=sac_params["eval_freq"],
        best_model_save_path=sac_params["save_model_path"],
        verbose=sac_params["verbose"],
    )

    # --- Entraînement ---
    model.learn(total_timesteps=sac_params["total_timesteps"], callback=callback, log_interval=1, tb_log_name=run_name)

    hparam_dict_clean = {}
    for k, v in sac_params.items():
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
    model._dump_logs()

    # --- Sauvegarde finale ---
    os.makedirs(sac_params["save_model_path"], exist_ok=True)
    model.save(os.path.join(sac_params["save_model_path"], sac_params["env_name"] + "_final"))
    env.close()
    eval_env.close()
    print("| Training finished and model saved.")
