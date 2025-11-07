from datetime import datetime, timedelta

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from grid.rl_data_mapper import RLDataMapper
from grid.solver import forecast_polynomial_trend
from grid.utils import BAT_DCH, BAT_MIN_SOC, BAT_SOC, BAT_SOC_INIT, HC_PRICE, HP_PRICE, SELL_PRICE


def _get_price_buy(current: datetime) -> float:
    """
    Return electricity purchase price at the current timestep.

    Args:
        current (datetime): current timestamp

    Returns:
        float: electricity price in €/kWh (not normalized)
    """
    hour = current.hour
    # Off-peak hours: 22-6 and 12-14
    if (hour >= 22 or hour < 6) or (12 <= hour < 14):
        price_buy = HC_PRICE
    else:
        price_buy = HP_PRICE

    return price_buy


class GridEnvSB3(gym.Env):
    """
    SB3-compatible environment for battery control in a microgrid.

    The agent controls battery power each minute over a single day,
    aiming to minimize electricity cost and respect SOC limits.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, data_vector: dict[datetime, RLDataMapper], training_mode: bool):
        """
        Initialize environment.

        Args:
            data_vector (dict): mapping from datetime to RLDataMapper with simulation data
            training_mode (bool): True for training, False for evaluation
        """
        super().__init__()
        self.data_vector = data_vector
        self.train_idx = 0
        self.training_mode = training_mode

        # Only timestamps at midnight are valid reset points
        all_dates = list(data_vector.keys())
        self.valid_dates = [date for date in all_dates if date.hour == 0 and date.minute == 0]

        # Action space: battery power in [-1, 1] kW
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation space: 7 instant features + 4 end-of-day + 4 forecasts
        n_features = 6 + 4 + 2 + 24  # = 61
        self.observation_space = spaces.Box(
            low=np.zeros(n_features, dtype=np.float32),
            high=np.ones(n_features, dtype=np.float32),
            dtype=np.float32
        )
        self.hourly_forecast_cache = {}

        self.state = None

    def reset(self, seed: datetime = None, options=None):
        """
        Reset environment at the start of a new episode (one day).

        Returns:
            tuple: (observation, info)
        """
        # Random start date
        if seed is None:
            seed_idx = np.random.randint(0, len(self.valid_dates))
        else:
            seed = seed.replace(hour=0, minute=0, second=0, microsecond=0)
            seed_idx = self.valid_dates.index(seed)
        start = self.valid_dates[seed_idx]

        stop = start + timedelta(days=0, hours=23, minutes=59)
        self.state = [start, stop, BAT_SOC_INIT, 0]
        self.hourly_forecast_cache = {}

        if self.training_mode:
            print(f"Training reset with start: {start}, stop: {stop}")
        else:
            print(f"| - Evaluating reset on seed: {start}, stop: {stop}")

        return self._get_obs(), {}

    def step(self, action):
        """
        Advance environment by one timestep (1 minute).
        Args:
            action (np.ndarray): battery power action [kW]
        Returns:
            tuple: (observation, reward, terminated, truncated, info)
        """
        current, stop, soc, prev_power = self.state
        battery_power = action[0] * BAT_DCH
        prev_soc = soc

        # Update SOC based on battery power and 1-min timestep
        new_soc = soc - battery_power * (60 / 3600)

        # Flags de fin
        terminated = False
        truncated = False

        # 1️⃣ SOC limit penalty
        soc_penalty = 0.0
        if new_soc > BAT_SOC:
            soc_penalty = -5
            new_soc = BAT_SOC
            battery_power = (soc - new_soc) * (3600 / 60)
        elif new_soc < BAT_MIN_SOC:
            soc_penalty = -5
            new_soc = BAT_MIN_SOC
            battery_power = (soc - new_soc) * (3600 / 60)

        # 2️⃣ Faisabilité du SOC final
        soc_final_penalty = 0.0
        t_rem = (stop - (current + timedelta(minutes=1))).seconds / 60
        soc_min_reach = new_soc - BAT_DCH * (t_rem / 60)
        soc_max_reach = new_soc + BAT_DCH * (t_rem / 60)
        if soc_max_reach < BAT_SOC_INIT:
            soc_final_penalty = -5
            new_soc = BAT_SOC_INIT - BAT_DCH * t_rem / 60
            battery_power = (soc - new_soc) * (3600 / 60)
        elif soc_min_reach > BAT_SOC_INIT:
            soc_final_penalty = -5
            new_soc = BAT_SOC_INIT + BAT_DCH * t_rem / 60
            battery_power = (soc - new_soc) * (3600 / 60)

        # 3️⃣ Cost-related reward
        price_buy = _get_price_buy(current)
        grid_power = (self.data_vector.get(current).charger_power
                      - self.data_vector.get(current).solar_power
                      - self.data_vector.get(current).wind_power
                      - battery_power)
        cost_reward = - (grid_power * (price_buy if grid_power > 0 else -SELL_PRICE) * 60 / 3600) / 2.7

        # 4️⃣ Bonus SOC en heures creuses (aligné sur pattern observé)
        bonus_HC = 0.0
        if battery_power < 0:
            if current.hour in list(range(5, 6)):
                bonus_HC = 2 * abs(battery_power) / BAT_DCH  # plus SOC = meilleur
            elif current.hour in list(range(13, 14)):
                bonus_HC = 2.5 * abs(battery_power) / BAT_DCH  # plus SOC = meilleur

        # 5️⃣ Reward total avec poids λ
        reward = soc_penalty + soc_final_penalty + cost_reward + bonus_HC
        # reward = - (battery_power / BAT_DCH - self.data_vector.get(current).battery_power / BAT_DCH) ** 2

        # erreur relative
        error = (battery_power / BAT_DCH - self.data_vector.get(current).battery_power / BAT_DCH)

        # pondération temporelle : plus forte au début de la journée
        # time_remaining_norm ∈ [0,1], proche de 1 le matin

        # reward gaussien borné ∈ [-1,0]
        sigma = 0.4  # largeur de tolérance autour de l’optimum
        reward = soc_penalty + soc_final_penalty + np.exp(- (error ** 2) / (2 * sigma ** 2)) - 1

        # Termination check
        if current + timedelta(minutes=1) >= stop:
            terminated = True

        # Mise à jour de l'état
        self.state = [current + timedelta(minutes=1), stop, new_soc, battery_power]

        info = {
            "soc":               new_soc,
            "battery_power":     battery_power,
            "soc_penalty":       soc_penalty,
            "soc_final_penalty": soc_final_penalty,
            "cost_reward":       cost_reward,
            "bonus_HC":          bonus_HC,
        }

        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        """
        Construct observation vector for current timestep.
        Forecasts are computed once per hour and cached to speed up computation.
        Returns:
            np.ndarray: observation array [14 + 24 + 24 features]
        """
        current, stop, soc, _ = self.state

        # --- Instant features ---
        d = self.data_vector[current]
        solar_p = d.solar_power
        # wind_p = d.wind_power
        load_p = d.charger_power
        is_vehicle = 1 if d.is_vehicle else 0
        queue_size = d.queue_size
        price_buy_norm = _get_price_buy(current) / HP_PRICE  # scaled relative to peak price

        soc_norm = soc / BAT_SOC
        solar_p_norm = solar_p / 500
        # wind_p_norm = wind_p / 250
        load_p_norm = load_p / 485
        queue_size_norm = queue_size / 80

        # --- End-of-day features ---
        time_remaining = (stop - current).total_seconds() / 60
        time_remaining_norm = time_remaining / 1440
        SOC_target = BAT_SOC_INIT / BAT_SOC
        hour = current.hour
        hour_sin = (np.sin(2 * np.pi * hour / 24) + 1) / 2
        hour_cos = (np.cos(2 * np.pi * hour / 24) + 1) / 2

        # --- Forecasts until end of day (hourly cached) ---
        # Compute horizon in minutes
        horizon = int((stop - current).total_seconds() // 60) + 1

        # --- Hourly polynomial forecast caching ---
        hour_start = current.replace(minute=0)
        if not hasattr(self, 'hourly_forecast_cache'):
            self.hourly_forecast_cache = {}
        if hour_start not in self.hourly_forecast_cache:
            end_of_day = current.replace(hour=23, minute=59)
            full_horizon = int((end_of_day - hour_start).total_seconds() // 60) + 1
            self.hourly_forecast_cache[hour_start] = {
                'solar': forecast_polynomial_trend(
                    self.data_vector, hour_start, 'solar_power',
                    horizon=full_horizon, history_days=4, poly_degree=7,
                    weights=np.array([0.5, 0.25, 0.125, 0.125])
                ),
                # 'wind':  forecast_polynomial_trend(
                #    self.data_vector, hour_start, 'wind_power',
                #    horizon=full_horizon, history_days=4, poly_degree=7,
                #    weights=np.array([0.5, 0.25, 0.125, 0.125])
                # )
            }

        forecasts = self.hourly_forecast_cache[hour_start]
        minute_offset = current.minute
        # Slice forecast to remaining horizon
        solar_forecast_full = forecasts['solar'][minute_offset:minute_offset + horizon]
        # wind_forecast_full = forecasts['wind'][minute_offset:minute_offset + horizon]

        # --- Aggregate per hour ---
        hours = np.array([(current + timedelta(minutes=i)).hour for i in range(horizon)])
        solar_hour_sum = np.bincount(hours, weights=solar_forecast_full, minlength=24)
        solar_hour_count = np.bincount(hours, minlength=24)
        # wind_hour_sum = np.bincount(hours, weights=wind_forecast_full, minlength=24)
        wind_hour_count = np.bincount(hours, minlength=24)

        solar_future_norm = np.divide(solar_hour_sum, solar_hour_count,
                                      out=np.zeros_like(solar_hour_sum, dtype=np.float32),
                                      where=solar_hour_count > 0) / 200
        # wind_future_norm = np.divide(wind_hour_sum, wind_hour_count,
        #                             out=np.zeros_like(wind_hour_sum, dtype=np.float32),
        #                             where=wind_hour_count > 0) / 250

        # --- Future vehicles and prices ---
        future_times = [t for t in pd.date_range(current + timedelta(minutes=1), stop, freq='min') if t in self.data_vector]
        future_vehicles = sum(self.data_vector[t].is_vehicle for t in future_times)
        future_prices = np.array([_get_price_buy(t) / HP_PRICE for t in future_times])
        future_price_norm = future_prices.mean() if future_prices.size > 0 else price_buy_norm
        future_vehicles_norm = future_vehicles / 80

        # --- Combine into observation ---
        state = np.concatenate([
            np.array([
                soc_norm, solar_p_norm, load_p_norm,  # wind_p_norm
                is_vehicle, queue_size_norm, price_buy_norm,
                time_remaining_norm, SOC_target, hour_sin, hour_cos,
                future_vehicles_norm, future_price_norm
            ], dtype=np.float32),
            solar_future_norm,
            # wind_future_norm
        ], dtype=np.float32)

        return state

    def compute_instant_cost(self, battery_power: float, truncated: bool = False) -> tuple[float, float]:
        """
        Compute the cost for the agent action and the optimal (linprog) action.
        If truncated=True, compute the cost to reach the final SOC (BAT_SOC_INIT).

        Args:
            battery_power (float): battery action chosen by the agent [kW]
            truncated (bool): whether to compute cost-to-go for truncated episode

        Returns:
            tuple:
                agent_cost (float)
                optimal_cost (float)
        """
        current, stop, soc, _ = self.state
        current = current - timedelta(minutes=1)
        # Agent grid power
        grid_power = (
                self.data_vector[current].charger_power
                - self.data_vector[current].solar_power
                # - self.data_vector[current].wind_power
                - battery_power
        )
        agent_price = _get_price_buy(current) if grid_power > 0 else SELL_PRICE
        agent_cost = grid_power * agent_price * 60 / 3600  # €

        # Optimal grid power
        lp_grid_power = (
                self.data_vector[current].charger_power
                - self.data_vector[current].solar_power
                # - self.data_vector[current].wind_power
                - self.data_vector[current].battery_power
        )
        lp_price = _get_price_buy(current) if lp_grid_power > 0 else SELL_PRICE
        optimal_cost = lp_grid_power * lp_price * 60 / 3600  # €

        return agent_cost, optimal_cost

    def render(self, mode="human"):
        """
        Print current SOC and battery power.
        """
        current, _, soc, battery_power = self.state
        print(f"[{current}] SOC={soc:.2f}, BatteryPower={battery_power:.2f}")
