import sys
import warnings
from datetime import datetime, timedelta

import numpy as np
from scipy.optimize import linprog

from grid.rl_data_mapper import RLDataMapper
from grid.solver import forecast_polynomial_trend, forecast_stepwise_mode
from grid.utils import *


def solve(data: dict[datetime, RLDataMapper], start: datetime, stop: datetime, debug: bool, nb_chargers: int) -> list[np.ndarray]:
    # Calculate the total number of time steps based on the start and stop times
    # TODO fix
    start = start + timedelta(minutes=1)
    stop = stop - timedelta(minutes=1)
    # end TODO
    time_diff = stop - start
    total_length = int(time_diff.total_seconds() // 60) + 1  # in minutes

    queue_size = np.zeros(total_length)
    solar_power = np.zeros(total_length)
    wind_power = np.zeros(total_length)
    charger_power = np.zeros(total_length)
    battery_power = np.zeros(total_length)
    soc = np.zeros(total_length)
    lp_soc = np.zeros(total_length)
    grid_power = np.zeros(total_length)

    # Iterate over the data and process each time step
    # Generate a list of time steps from start to stop with a 1-minute interval
    time = [start + timedelta(minutes=i) for i in range(total_length)]
    last_soc = 0  # BAT_SOC_INIT + (60 / 3600) * 20
    for i, current_time in enumerate(time):
        if current_time in data:
            # Retrieve data for the current time step
            rl_data = data[current_time]
            queue_size[i] = rl_data.queue_size
            solar_power[i] = rl_data.solar_power
            wind_power[i] = rl_data.wind_power
            charger_power[i] = rl_data.charger_power
            lp_soc[i] = rl_data.battery_soc

            if i != 0:
                battery_power_i, soc_i, grid_power_i = mpc(time, i, data, last_soc)
                battery_power[i] = battery_power_i
                soc[i] = soc_i
                last_soc = soc_i
                # grid_power[i] = rl_data.charger_power - rl_data.wind_power - rl_data.solar_power - battery_power[i]
                grid_power[i] = grid_power_i
            else:
                battery_power[i] = rl_data.battery_power
                soc[i] = rl_data.battery_soc
                last_soc = soc[i]
                grid_power[i] = rl_data.charger_power - rl_data.solar_power - battery_power[i]  # - rl_data.wind_power
            print(f'| - Simulate for date : {current_time}')

        else:
            raise ValueError(f"The computed time {current_time} is not in the provided dataset.")

    # Return the simulation results as a list of numpy arrays
    return [time, queue_size, solar_power, wind_power, charger_power, battery_power, grid_power, soc, lp_soc]


def mpc(time: list[datetime], time_idx: int, data: dict[datetime, RLDataMapper], last_soc) -> tuple[int, int, int]:
    # MPC controller with linear programming and 4-variable formulation (P_grid+, P_grid-)
    total_length = len(time) - time_idx + 1
    current_time = time[time_idx]

    # Forecast solar using polynomial trend
    last_solar = getattr(data[time[time_idx - 1]], "solar_power") if time[time_idx - 1] in data else 0
    solar_power = forecast_polynomial_trend(
        data=data,
        current_time=current_time,
        key="solar_power",
        horizon=total_length - 1,
        weights=[0.5, 0.25, 0.125, 0.125],
        history_days=4
    )
    # Forecast wind using polynomial trend
    # last_wind = getattr(data[time[time_idx - 1]], "wind_power") if time[time_idx - 1] in data else 0
    # wind_power = forecast_polynomial_trend(
    #    data=data,
    #     current_time=current_time,
    #    key="wind_power",
    #     horizon=total_length - 1,
    #    weights=[0.5, 0.25, 0.125, 0.125],
    #     history_days=4
    # )
    last_charger = getattr(data[time[time_idx - 1]], "charger_power") if time[time_idx - 1] in data else 0
    current_charger = getattr(data[current_time], "charger_power") if current_time in data else 0
    charger_power = forecast_stepwise_mode(
        data=data,
        current_time=current_time,
        key="charger_power",
        horizon=total_length - 2,
        weights=[0.5, 0.25, 0.125, 0.125],
        history_days=4
    )
    solar_power = np.insert(solar_power, 0, last_solar)
    # wind_power = np.insert(wind_power, 0, last_wind)
    charger_power = np.insert(charger_power, 0, [last_charger, current_charger])

    time_conversion = 60 / 3600

    # Define bounds
    lb = np.zeros(4 * total_length)
    ub = np.zeros(4 * total_length)

    lb[:total_length] = BAT_MIN_SOC  # SoC lower bound
    lb[total_length:2 * total_length] = -BAT_DCH  # Battery discharge lower bound
    lb[2 * total_length:3 * total_length] = 0  # P_grid+ >= 0
    lb[3 * total_length:] = 0  # P_grid- >= 0

    ub[:total_length] = BAT_SOC  # SoC upper bound
    ub[total_length:2 * total_length] = BAT_DCH  # Battery discharge upper bound
    ub[2 * total_length:3 * total_length] = np.inf  # No upper bound for P_grid+
    ub[3 * total_length:] = np.inf  # No upper bound for P_grid-

    # Constraint matrices
    A1 = np.eye(total_length)
    A1[1:, :-1] -= np.eye(total_length - 1)  # SoC continuity

    A2 = np.eye(total_length) * time_conversion
    A2[0, 0] = 0  # First row zeroed for initial SoC

    A3 = np.zeros((total_length, total_length))  # Empty block

    A45 = np.eye(total_length)  # Battery power
    A6 = np.eye(total_length)  # P_grid+
    A7 = -np.eye(total_length)  # -P_grid-

    # Equality matrix A_eq and vector b_eq
    A_eq = np.block([
        [A1, A2, A3, A3],  # SoC dynamics
        [A3, A45, A6, A7]  # Power balance
    ])

    b_eq = np.zeros(2 * total_length)
    b_eq[0] = last_soc  # Initial SoC
    b_eq[total_length:] = charger_power - solar_power  # - wind_power  # Power balance

    # Add daily SoC continuity constraint (if needed)
    for i in range(total_length):
        current_time = time[time_idx + i - 1]
        if current_time.hour == 23 and current_time.minute == 59:
            new_row = np.zeros(4 * total_length)
            new_row[i] = 1  # SoC variable
            A_eq = np.vstack([A_eq, new_row])
            b_eq = np.append(b_eq, BAT_SOC_INIT)

    # Objective function (minimize cost of grid usage)
    price_HC = HC_PRICE * time_conversion
    price_HP = HP_PRICE * time_conversion
    sell_price = SELL_PRICE * time_conversion

    f = np.zeros(4 * total_length)
    for i in range(total_length):
        current_time = time[time_idx + i - 1]
        hour = current_time.hour

        # Grid cost: off-peak vs peak
        if (hour >= 22 or hour < 6) or (12 <= hour < 14):
            f[2 * total_length + i] = price_HC
        else:
            f[2 * total_length + i] = price_HP

        # Grid injection revenue (negative cost)
        f[3 * total_length + i] = -sell_price

    # Solve LP
    warnings.filterwarnings("ignore", category=UserWarning, message=".*Unrecognized options detected.*")

    result = linprog(f, A_eq=A_eq, b_eq=b_eq,
                     bounds=[(lb[i], ub[i]) for i in range(4 * total_length)],
                     method='highs',
                     options={'tol': 1e-9})

    if "Status 7" not in result.message:
        print(f"| [MPC ERROR] Unexpected linprog failure: {result.message}")
        sys.exit(1)

    if not result.success:
        print(f"| [MPC ERROR] Linprog failed at time step {time[time_idx]}: {result.message}")
        return 0, BAT_SOC_INIT  # fallback values

    x = result.x
    soc = x[:total_length]
    battery_power = x[total_length:2 * total_length]
    grid_plus = x[2 * total_length:3 * total_length]
    grid_minus = x[3 * total_length:]

    return battery_power[1], soc[1], grid_plus[1] - grid_minus[1]
