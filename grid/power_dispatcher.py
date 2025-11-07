from collections import deque
from random import randint

import numpy as np

from grid.utils import *


class PowerDispatcher:
    def __init__(self, total_timestep, nb_chargers):
        self.chargers = [Charger(total_timestep + 1) for _ in range(nb_chargers)]
        self.queue = deque()

    def charger_timestep(self, value, timestep, debug: bool) -> tuple[int, float]:
        # Remove vehicles from chargers if they are finished charging
        for charger in self.chargers:
            charger.is_charged(timestep)

        # Add vehicles from the queue to available chargers
        start_index = randint(0, len(self.chargers) - 1)
        for i in range(len(self.chargers)):
            charger = self.chargers[(start_index + i) % len(self.chargers)]  # Wrap around if needed
            if charger.is_free(timestep) and self.queue:
                vehicle = self.queue.popleft()  # Assign vehicle from the queue
                charger.set_new_vehicle(vehicle, timestep)

        # Add new vehicle to queue or assign to charger
        if value.is_vehicle:
            start_index = randint(0, len(self.chargers) - 1)
            assigned = False  # Flag to track if vehicle is assigned

            for i in range(len(self.chargers)):
                charger = self.chargers[(start_index + i) % len(self.chargers)]
                if charger.is_free(timestep):
                    charger.set_new_vehicle(value, timestep)
                    if debug:
                        print(f"|  Vehicle {value.model} (SOC={value.soc / value.battery_capacity * 100:.2f}%) entering charger at {timestep}.")
                    assigned = True
                    break  # Vehicle assigned, exit loop

            # If no charger is free, add vehicle to the queue
            if not assigned:
                self.queue.append(value)
                if debug:
                    print(f"|  Vehicle {value.model} (SOC={value.soc / value.battery_capacity * 100:.2f}%) entering queue at {timestep}.")

        # Update chargers and accumulate charging power
        cumulated_power = 0
        for charger in self.chargers:
            cumulated_power += charger.update(timestep)

        return len(self.queue), cumulated_power

    def get_chargers(self):
        """Returns the list of chargers."""
        return self.chargers


class Charger:
    def __init__(self, total_timestep):
        self.soc = np.zeros(total_timestep)
        self.charging_power = np.zeros(total_timestep)
        self.battery_capacity = np.zeros(total_timestep)
        self.model = [None] * total_timestep
        # Polynomial coefficients for the charging power yield curve
        self.p_charging = [5.65776118800624e-10, -2.86380125762445e-07, 5.76271992893520e-05,
                           -0.00585829971061328, 0.282853368759891, 92.0931103128405]

    def is_free(self, timestep):
        return self.model[timestep] is None

    def reset(self, timestep):
        self.model[timestep] = None
        self.charging_power[timestep] = 0
        self.battery_capacity[timestep] = 0
        self.soc[timestep] = 0

    def set_new_vehicle(self, value, timestep):
        self.model[timestep] = value.model
        self.charging_power[timestep] = value.charging_power
        self.battery_capacity[timestep] = value.battery_capacity
        self.soc[timestep] = value.soc

    def is_charged(self, timestep):
        if not self.is_free(timestep) and self.soc[timestep] >= 0.8 * self.battery_capacity[timestep]:
            self.reset(timestep)

    def update(self, timestep):
        power_needed = 0
        if not self.is_free(timestep):
            # Limit charging power to a maximum threshold of 150 kW
            charging_power = min(self.charging_power[timestep], POWER_CHARGING_THRESHOLD)
            # Calculate the power needed using the charging power yield curve
            power_yield = np.polyval(self.p_charging, charging_power)
            if power_yield <= 0:
                raise ValueError("Polynomial evaluation resulted in a non-positive yield.")
            # Update SOC, charging power, and other state variables for the next timestep
            power_needed = 100 * charging_power / power_yield
            self.soc[timestep + 1] = self.soc[timestep] + charging_power / 60
            self.charging_power[timestep + 1] = self.charging_power[timestep]
            self.battery_capacity[timestep + 1] = self.battery_capacity[timestep]
            self.model[timestep + 1] = self.model[timestep]
        return power_needed
