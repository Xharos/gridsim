import random
from datetime import datetime, timedelta

import numpy as np

from grid import csv
from grid.utils import *


def generate_traffic_vector(perc_elec: float, dist_grid: int, dist_next_grid: int,
                            datas: list[tuple[dict[datetime, int], dict[datetime, list[float]]]],
                            debug=False) -> np.ndarray:
    """
    Generates a traffic vector for electric vehicles (EVs) based on weather and sensor data, calculating power outputs from wind and solar systems,
    and assigning vehicles to available charging stations.

    Args:
        perc_elec (float): The percentage of electric vehicles (EVs) in the fleet (0 to 1).
        dist_grid (int): The distance from the vehicle's starting point to the grid in kilometers.
        dist_next_grid (int): The distance from the current grid to the next grid in kilometers.
        datas (list): A list of tuples, where each tuple contains:
            - sensor (dict): A dictionary with datetime keys and vehicle count values.
            - weather (dict): A dictionary with datetime keys and a list of three weather-related values
              (temperature, irradiance, and wind speed) for each datetime.
        debug (bool): If set to True, debug output will be printed for vehicle assignments.

    Returns:
        np.ndarray: A NumPy array containing the generated traffic vector with the following columns:
            - Time (datetime)
            - Temperature (°C)
            - Irradiance (W/m^2)
            - Solar power (kW)
            - Wind speed (m/s)
            - Wind power (kW)
            - EV model (if assigned to charging, else 0)
            - EV SOC (State of Charge at grid)
            - EV battery capacity (kWh)
            - EV charging power (kW)

    Notes:
        - The function assumes that the weather data is provided for hourly intervals and that the time vector is created for minute-level granularity.
        - Wind turbine and solar panel power outputs are calculated based on physical formulas, with wind power adjusted for cut-in, rated, and cut-out speeds.
        - Vehicles are assigned to charging stations based on available time slots, ensuring that no more than 60 vehicles are assigned per hour.
        - The SOC and energy consumption of the vehicle are determined based on the weather conditions and the distance traveled.
        - A random EV model is selected based on predefined vehicle distributions.
    """

    # Initialize lists for the time vectors and arrays
    results = []
    vehicles = csv.read_ev_cars()

    for sensor, weather in datas:
        # Find the first and last datetime in the current dataset
        start_time = min(sensor.keys())  # Assuming keys are datetime objects
        end_time = max(sensor.keys()) + timedelta(minutes=59)  # Extend end_time by 1 hour
        print(
            f"The largest date detected is {end_time - timedelta(minutes=59)} (extended to cover last hour: {end_time})")

        # Generate a time vector with a 1-minute timestep
        time_vector = [
            start_time + timedelta(minutes=i)
            for i in range(int((end_time - start_time).total_seconds() // 60) + 1)  # cover from 23 to 00
        ]

        # Generate an hour vector from the 1-minute time_vector
        hour_vector = list({time.replace(minute=0, second=0, microsecond=0) for time in time_vector})

        # Sort the resulting set to ensure chronological order
        hour_vector = sorted(hour_vector)

        # Prepare for interpolation
        hourly_times = np.array([time.timestamp() for time in hour_vector])  # Hourly timestamps
        minute_times = np.array([time.timestamp() for time in time_vector])  # Minute-level timestamps

        # Extract hourly values for interpolation
        temperature_values = np.array([weather.get(time)[0] for time in hour_vector])
        irradiance_values = np.array([weather.get(time)[1] for time in hour_vector])
        wind_values = np.array([weather.get(time)[2] for time in hour_vector])

        # Interpolate all values to minute-level
        temperature_interpolated = np.interp(minute_times, hourly_times, temperature_values)
        irradiance_interpolated = np.interp(minute_times, hourly_times, irradiance_values)
        wind_interpolated = np.interp(minute_times, hourly_times, wind_values)

        # Calculate wind turbine and solar power in one go
        power_wind_hour_single = 0.5 * RHO * A_TURB * CP * wind_interpolated ** 3 / 1e3  # [kW]

        # Apply wind speed limits
        power_wind_hour_single[
            (wind_interpolated < V_CUT_IN) | (wind_interpolated > V_CUT_OUT)] = 0  # No power outside limits
        power_wind_hour_single[wind_interpolated >= V_RATED] = P_RATED  # Rated power for high wind speeds

        # Total power for all turbines
        power_wind_hour_total = NUM_TURBINES * power_wind_hour_single  # Total power [kW]

        # Solar panel power
        power_solar_hour = irradiance_interpolated * A_SOLAR / 1000  # [kW]

        # Create the matrix in one go
        matrix = np.column_stack([
            time_vector,  # Time
            temperature_interpolated,  # Temperature
            irradiance_interpolated,  # Irradiance
            power_solar_hour,  # Solar panel power
            wind_interpolated,  # Wind speed
            power_wind_hour_total,  # Wind turbine power
            np.zeros_like(minute_times),  # Placeholder for vehicle info
            np.zeros_like(minute_times),  # Placeholder for vehicle info
            np.zeros_like(minute_times),  # Placeholder for vehicle info
            np.zeros_like(minute_times)  # Placeholder for vehicle info
        ])

        last_month = None  # Track the last month for comparison
        for hour, num_v in sensor.items():
            num_ev = int(num_v * perc_elec)
            if hour.month != last_month:
                if last_month is not None:
                    print()  # Move to the next line
                last_month = hour.month

                # Print the vehicle count for the current hour with carriage return to overwrite
            print(f"| - Processing {num_ev} vehicles at {hour}", end='\r')

            # Count the current number of vehicles assigned to the hour
            current_vehicle_count = 0

            for _ in range(num_ev):
                # Randomly select an EV model based on distribution
                selected_vehicle = random.choices(vehicles, weights=[car.total_sell for car in vehicles])[0]
                # Get the temperature for the current hour
                temperature = weather.get(hour)[0]
                # Choose the weather consumption based on temperature
                if temperature < TEMP_THRESHOLD:
                    weather_consumption = selected_vehicle.cold_weather_consumption
                else:
                    weather_consumption = selected_vehicle.mild_weather_consumption
                # Calculate the state of charge (SOC) at the grid based on the initial uniform sampled  SOC and distance traveled
                soc_inf = weather_consumption * dist_grid / 1000 + 0.1 * selected_vehicle.battery_capacity
                soc_sup = selected_vehicle.battery_usable
                soc_init = (soc_sup - soc_inf) * random.random() + soc_inf
                # Energy needed to reach the charging station
                energy_consumption = weather_consumption * dist_grid
                soc_at_grid = soc_init - energy_consumption / 1000
                if soc_at_grid - weather_consumption * dist_next_grid / 1000 <= 0:
                    # Find the time slot for this vehicle
                    slot_time = hour.replace(minute=0)  # Start of the hour
                    # Only attempt to assign vehicles if there is space (less than 60 vehicles)
                    if current_vehicle_count < 60:
                        while True:  # we can do that because we have tested that it exists a possibility (<60)
                            slot_time_with_minute = slot_time + timedelta(minutes=random.randint(0, 59))
                            minute_index = time_vector.index(slot_time_with_minute)
                            if matrix[minute_index][6] == 0:
                                matrix[minute_index][6] = selected_vehicle.model
                                matrix[minute_index][7] = soc_at_grid
                                matrix[minute_index][8] = selected_vehicle.battery_capacity
                                matrix[minute_index][9] = selected_vehicle.charge_power
                                current_vehicle_count += 1
                                if debug:
                                    print(
                                        f"|  - hour_count={current_vehicle_count}, assign {selected_vehicle} at {slot_time_with_minute}.")
                                break

        # Extend the results with the current dataset's matrix
        results.extend(matrix)

    # Convert results to a numpy array for consistency
    return np.array(results, dtype=object)
