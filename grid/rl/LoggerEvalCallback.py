import io
import os
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image as PILImage  # rename PIL Image to avoid conflict
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Image

from grid.rl_data_mapper import RLDataMapper
from grid.utils import BAT_DCH, BAT_MIN_SOC, BAT_SOC, BAT_SOC_INIT

TIMES = [datetime(2000, 1, 1) + timedelta(minutes=i) for i in range(24 * 60)]


class CustomEvalCallback(BaseCallback):
    def __init__(
            self,
            eval_env,
            data: dict[datetime, RLDataMapper],
            n_eval_episodes=3,
            eval_freq=1439 * 2,
            best_model_save_path=None,
            verbose=1
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.data = data
        self.best_model_save_path = best_model_save_path
        self.best_mean_reward = -np.inf
        # --- Génération des seeds fixes pour l’évaluation ---
        rng = np.random.default_rng()
        self.eval_seeds = rng.choice(
            list(self.data.keys()),
            size=n_eval_episodes,
            replace=False
        )

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            episode_rewards = []
            episode_lengths = []
            episode_agent_costs = []
            episode_final_socs = []
            episode_lp_costs = []
            all_actions = []
            all_socs = []
            all_start_days = []
            all_lp_socs = []

            for ep in range(self.n_eval_episodes):
                obs = self.eval_env.reset(seed=self.eval_seeds[ep])[0]
                start_day = self.eval_env.env.state[0].strftime("%d/%m/%y")  # récupère le jour au format jj/mm/aa
                terminated, truncated = False, False
                ep_reward = 0.0
                ep_length = 0
                ep_agent_cost = 0.0
                ep_lp_cost = 0.0
                ep_actions = []
                lp_socs = []
                ep_socs = [BAT_SOC_INIT]

                while not (terminated or truncated):
                    action, _ = self.model.predict(obs, deterministic=True)

                    # Step environment for reward
                    obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                    action = self.eval_env.env.state[3]
                    a = float(action[0]) if isinstance(action, (list, tuple, np.ndarray)) else float(action)
                    ep_actions.append(action)
                    lp_socs.append(self.data[self.eval_env.env.state[0]].battery_soc)
                    ep_socs.append(self.eval_env.env.state[2])
                    ep_reward += reward
                    ep_length += 1

                    # Compute instant costs (agent vs LP)
                    agent_cost, lp_cost = self.eval_env.env.compute_instant_cost(action)
                    ep_agent_cost += agent_cost
                    ep_lp_cost += lp_cost

                final_soc = self.eval_env.env.state[2] / BAT_SOC  # state = [current, stop, soc, battery_power]

                episode_final_socs.append(final_soc * 100)
                episode_rewards.append(ep_reward)
                episode_lengths.append(ep_length)
                episode_agent_costs.append(ep_agent_cost)
                episode_lp_costs.append(ep_lp_cost)
                all_actions.append(ep_actions)
                all_lp_socs.append(lp_socs)
                all_socs.append(ep_socs)
                all_start_days.append(start_day)

            # Compute statistics
            mean_reward = np.mean(episode_rewards)
            std_reward = np.std(episode_rewards)
            mean_length = np.mean(episode_lengths)
            mean_final_soc = np.mean(episode_final_socs)
            std_final_soc = np.std(episode_final_socs)

            # Compute relative error: (agent cost - LP cost) / LP cost
            daily_cost_diffs = np.array(episode_agent_costs) - np.array(episode_lp_costs)
            daily_cost_rel_errors = 100 * daily_cost_diffs / np.maximum(np.abs(np.array(episode_lp_costs)), 1e-6)
            avg_daily_rel_error = np.mean(daily_cost_rel_errors)
            std_daily_rel_error = np.std(daily_cost_rel_errors)

            last_part = os.path.basename(self.best_model_save_path)
            suffix = last_part.split("_")[-1]

            fig, ax = plt.subplots(figsize=(10, 5))
            soc_min_zone = []
            soc_max_zone = []

            for t_idx in range(len(TIMES)):
                t_rem = len(TIMES) - t_idx - 1  # minutes restantes
                soc_max_reach = BAT_SOC_INIT + BAT_DCH * (t_rem / 60)  # charge max possible
                soc_min_reach = BAT_SOC_INIT - BAT_DCH * (t_rem / 60)  # décharge max possible
                soc_max_reach = min(soc_max_reach, BAT_SOC)
                soc_min_reach = max(soc_min_reach, BAT_MIN_SOC)
                soc_max_zone.append(soc_max_reach / BAT_SOC * 100)
                soc_min_zone.append(soc_min_reach / BAT_SOC * 100)

            ax.fill_between(TIMES, soc_min_zone, soc_max_zone, color='gray', alpha=0.1, label='Feasible SOC zone')
            ax.plot(TIMES, soc_max_zone, color='gray', linestyle='dashed', linewidth=1)
            ax.plot(TIMES, soc_min_zone, color='gray', linestyle='dashed', linewidth=1)
            for i in range(len(all_socs)):
                len_min = min(len(all_socs[i]), len(all_lp_socs[i]))
                times_to_plot = TIMES[:len_min]
                ax.plot(times_to_plot, [s / BAT_SOC * 100 for s in all_socs[i][:len_min]], color=f"C{i}",
                        label=f"Seed: {all_start_days[i]}, lp={float(episode_lp_costs[i]):.1f}, agent={float(episode_agent_costs[i]):.1f}")
                ax.plot(times_to_plot, [s / BAT_SOC * 100 for s in all_lp_socs[i][:len_min]], color=f"C{i}",
                        linestyle='--', alpha=0.5)

            ax.set_xlabel('Time (h)', fontsize=12)
            ax.set_ylabel('Battery SOC (%)', fontsize=12)
            ax.set_title(
                f"{suffix} SOC evaluation on step {self.n_calls}, avg_price_error={float(avg_daily_rel_error):.2f}%",
                fontsize=14)
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax.legend(loc='upper left', fontsize=10)

            # Convert Matplotlib figure to a PNG image
            buf = io.BytesIO()
            fig.savefig(buf, format='png')
            buf.seek(0)
            plt.close(fig)  # close figure to free memory

            # Read image with PIL and convert to numpy array
            img = np.array(PILImage.open(buf).convert("RGB"))

            # Log everything to TensorBoard / SB3 logger
            self.model.logger.record("eval/mean_reward", mean_reward)
            self.model.logger.record("eval/std_reward", std_reward)
            self.model.logger.record("eval/mean_ep_length", mean_length)
            self.model.logger.record("eval/mean_daily_cost_rel_error", avg_daily_rel_error)
            self.model.logger.record("eval/std_daily_cost_rel_error", std_daily_rel_error)
            self.model.logger.record("eval/mean_final_soc", mean_final_soc)
            self.model.logger.record("eval/std_final_soc", std_final_soc)
            self.model.logger.record("eval/final_soc_hist", Image(img, dataformats="HWC"), exclude=("stdout", "log", "csv", "json"))
            self.model.logger.dump(self.n_calls)

            if self.verbose >= 1:
                print(f"[Eval] Step {self.num_timesteps}: "
                      f"mean_reward={mean_reward:.2f} ± {std_reward:.2f}, "
                      f"mean_length={mean_length:.2f}, "
                      f"avg_daily_rel_error={avg_daily_rel_error:.4f}")

            # Save best model
            if mean_reward > self.best_mean_reward and self.num_timesteps > 1439 * 60:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best"))
                self.best_mean_reward = mean_reward
            if self.num_timesteps % (1439 * 50) == 0:
                self.model.save(os.path.join(self.best_model_save_path, f"checkpoint_{self.num_timesteps}"))

        return True
