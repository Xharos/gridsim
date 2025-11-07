from datetime import datetime, timedelta

import numpy as np

from grid.csv import CSVFile
from grid.csv.csv_operations import erase_if_exist, write_append_linprog_solution
from grid.data_mapper import DataMapper
from grid.solver import lin_prog_solver


def generate(data: dict[datetime, DataMapper], start: datetime, stop: datetime, debug: bool, nb_chargers: int, save: bool = False) -> None:
    if save:
        if erase_if_exist(CSVFile.LIN_PROG_SOL):
            print(f"| ↪ Erase the previous save file")

    current_start = start
    missing_start = datetime(2019, 12, 31, 23, 59)
    missing_stop = datetime(2020, 12, 31, 23, 59)
    while current_start < stop:
        # Skip the missing data interval
        if missing_start <= current_start <= missing_stop:
            print(f"Skipping interval from {current_start} to {missing_stop} due to missing data.")
            current_start = missing_stop + timedelta(minutes=1)
            continue

        if missing_start < current_start + timedelta(days=3, hours=23, minutes=59) < missing_stop:
            current_stop = missing_start
        else:
            current_stop = min(current_start + timedelta(days=3, hours=23, minutes=59), stop)

        # Simulate the lin_prog solver
        [time, irradiance, solar_power, wind_speed, wind_power, nv_soc, nv_battery_capacity, nv_charging_power, _,
         battery_power, queue_size, charger_power, _, soc] = lin_prog_solver.solve(data, current_start, current_stop, debug, nb_chargers)

        # Save the results to file
        linprog_vector = np.column_stack([time, irradiance, solar_power, wind_speed, wind_power, nv_soc, nv_battery_capacity, nv_charging_power, battery_power, soc, queue_size, charger_power])
        write_append_linprog_solution(linprog_vector)

        # Move to the next 7-day interval
        current_start += timedelta(days=4)
