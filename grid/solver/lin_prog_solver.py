import warnings
from datetime import datetime, timedelta

import numpy as np
from scipy.optimize import linprog

from grid.data_mapper import DataMapper
from grid.power_dispatcher import PowerDispatcher
from grid.utils import *


def solve(data: dict[datetime, DataMapper], start: datetime, stop: datetime, debug: bool, nb_chargers: int) -> list[np.ndarray]:
    # Calculate the total number of time steps based on the start and stop times
    time_diff = stop - start
    total_length = int(time_diff.total_seconds() // 60) + 1  # in minutes

    # Initialize arrays to store simulation data for each time step
    solar_power = np.zeros(total_length)
    irradiance = np.zeros(total_length)
    wind_power = np.zeros(total_length)
    wind_speed = np.zeros(total_length)
    charger_power = np.zeros(total_length)
    queue_size = np.zeros(total_length)
    nv_soc = np.zeros(total_length)
    nv_charging_power = np.zeros(total_length)
    nv_battery_capacity = np.zeros(total_length)

    # Create a PowerDispatcher object to manage the chargers
    dispatcher = PowerDispatcher(total_length, nb_chargers)

    # Iterate over the data and process each time step
    # Generate a list of time steps from start to stop with a 1-minute interval
    time = [start + timedelta(minutes=i) for i in range(total_length)]
    for i, current_time in enumerate(time):
        if current_time in data:
            # Retrieve data for the current time step
            value = data[current_time]
            solar_power[i] = value.solar_power
            irradiance[i] = value.irradiance
            wind_power[i] = value.wind_power
            wind_speed[i] = value.wind_speed
            nv_soc[i] = value.soc
            nv_charging_power[i] = value.charging_power
            nv_battery_capacity[i] = value.battery_capacity

            # Simulate the charger timestep and update the queue size and charging power
            [vehicle_in_queue, cumulated_power] = dispatcher.charger_timestep(value, i, debug)
            queue_size[i] = vehicle_in_queue
            charger_power[i] = cumulated_power
        else:
            raise ValueError(f"The computed time {current_time} is not in the provided dataset.")

    # Retrieve the final state of the chargers after simulation
    chargers = dispatcher.get_chargers()

    # Conversion factor from minutes to hours (since prices are in €/h)
    time_conversion = 60 / 3600

    # Length of the optimization variable: [SoC, P_batt, P_grid+, P_grid-]
    x_length = 4 * total_length

    # --- Variable bounds ---

    lb = np.zeros(x_length)
    ub = np.zeros(x_length)

    # Bounds for SoC
    lb[:total_length] = BAT_MIN_SOC
    ub[:total_length] = BAT_SOC

    # Bounds for battery power
    lb[total_length:2 * total_length] = -BAT_DCH
    ub[total_length:2 * total_length] = BAT_DCH

    # Bounds for P_grid+ ≥ 0 (imported power)
    lb[2 * total_length:3 * total_length] = 0
    ub[2 * total_length:3 * total_length] = np.inf

    # Bounds for P_grid- ≥ 0 (exported power)
    lb[3 * total_length:] = 0
    ub[3 * total_length:] = np.inf

    # --- Equality constraints ---

    # SoC dynamics:
    # soc[t] - soc[t-1] = P_batt[t] * Δt
    # Expressed as A1 * soc + A2 * P_batt = 0

    # A1: identity minus shifted identity
    A1 = np.eye(total_length)
    A1[1:, :-1] -= np.eye(total_length - 1)

    # A2: time scaling for battery power integration
    A2 = np.eye(total_length) * time_conversion
    A2[0, 0] = 0  # No integration at time 0

    # Zero blocks
    A3 = np.zeros((total_length, total_length))  # For P_grid+
    A4 = np.zeros((total_length, total_length))  # For P_grid-

    # First block: SoC update equation
    Aeq_soc = np.block([A1, A2, A3, A4])

    # Power balance:
    # P_charger[t] = P_solar[t] + P_wind[t] + P_batt[t] + P_grid+[t] - P_grid-[t]
    # Rearranged as:
    # P_batt + P_grid+ - P_grid- = P_charger - P_solar - P_wind

    # A5: zeros for soc (not involved in power balance)
    A5 = np.zeros((total_length, total_length))

    # A6: identity for P_batt
    A6 = np.eye(total_length)

    # A7: identity for P_grid+
    A7 = np.eye(total_length)

    # A8: negative identity for P_grid-
    A8 = -np.eye(total_length)

    # Second block: power balance constraint
    Aeq_power = np.block([A5, A6, A7, A8])

    # Stack all equality constraints
    A_eq = np.block([
        [Aeq_soc],
        [Aeq_power]
    ])

    # --- Right-hand side vector b_eq ---

    b_eq = np.zeros(2 * total_length)

    # Initial SoC constraint
    b_eq[0] = BAT_SOC_INIT

    # Power balance right-hand side
    net_load = charger_power - solar_power  # - wind_power
    b_eq[total_length:] = net_load

    # --- 24h SoC periodicity constraint (optional, daily continuity) ---
    for i in range(total_length):
        current_time = time[i]
        if current_time.hour == 23 and current_time.minute == 59:
            new_row = np.zeros(x_length)
            new_row[0] = 1  # soc[0]
            new_row[i] = -1  # soc[i]
            A_eq = np.vstack([A_eq, new_row])
            b_eq = np.append(b_eq, 0)

    # --- Objective function f ---

    f = np.zeros(x_length)
    price_HC = HC_PRICE * time_conversion
    price_HP = HP_PRICE * time_conversion
    sell_price = SELL_PRICE * time_conversion

    for i in range(total_length):
        hour = time[i].hour
        # Determine time period: off-peak (HC) or peak (HP)
        is_off_peak = (hour >= 22 or hour < 6) or (12 <= hour < 14)
        if is_off_peak:
            f[2 * total_length + i] = price_HC  # Cost of imported power
        else:
            f[2 * total_length + i] = price_HP

        f[3 * total_length + i] = -sell_price  # Revenue from exported power (to maximize revenue → minimize negative)

    # --- Solve the LP problem ---

    warnings.filterwarnings("ignore", category=UserWarning, message=".*Unrecognized options detected.*")

    result = linprog(
        f,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(lb[i], ub[i]) for i in range(x_length)],
        method='highs',
        options={'tol': 1e-9}
    )

    print(f"| Optimization done from {start} to {stop}")
    if debug:
        print(f"|  ↪ Status: {result.message}")
        print(f"|  ↪ Iterations: {result.nit}")
        print(f"|  ↪ Objective value: {result.fun:.2f}€")

    # Extract optimized variables from result
    x = result.x
    soc = x[:total_length]  # Optimized state of charge (SoC)
    battery_power = x[total_length:2 * total_length]  # Optimized battery power
    P_grid_pos = x[2 * total_length:3 * total_length]  # Grid import (P_grid+)
    P_grid_neg = x[3 * total_length:]  # Grid export (P_grid-)
    grid_power = P_grid_pos - P_grid_neg  # Net grid power

    # --- Consistency test: ensure P_grid+ and P_grid- are never both active ---
    tolerance = 1e-5  # Numerical tolerance for floating point comparisons
    for t in range(total_length):
        if P_grid_pos[t] > tolerance and P_grid_neg[t] > tolerance:
            print(f"⚠️ Inconsistency at t={t}: P_grid+ = {P_grid_pos[t]:.4f}, P_grid- = {P_grid_neg[t]:.4f}")

    # Return the simulation results as a list of numpy arrays
    return [time, irradiance, solar_power, wind_speed, wind_power, nv_soc, nv_battery_capacity, nv_charging_power, chargers, battery_power, queue_size, charger_power, grid_power, soc]
