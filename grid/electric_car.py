class ElectricCar:
    """
    Represents an electric car with various specifications and performance attributes.

    Attributes:
        model (str): The model name of the electric car.
        total_sell (int): Total number of units sold.
        battery_capacity (float): The total capacity of the battery in kWh.
        battery_usable (float): The usable capacity of the battery in kWh.
        efficiency (float): The battery efficiency in %.
        energy_consumption (float): Energy consumption in Wh per km.
        driving_range (float): Maximum driving range on a full charge in km.
        charging_time (float): Time required to fully charge the car in minutes.
        charging_rate (float): Rate of charging in km per hour.
        max_charging_power (float): Maximum power at which the car can charge in kW.
        charge_power (float): Current power at which the car is charging in kW.
        cold_weather_consumption (float): Energy consumption in cold weather in Wh per km.
        mild_weather_consumption (float): Energy consumption in mild weather in Wh per km.
    """

    def __init__(self, model, total_sell, battery_capacity, battery_usable, efficiency,
                 energy_consumption, driving_range, charging_time, charging_rate,
                 max_charging_power, charge_power, cold_weather_consumption, mild_weather_consumption):
        """
        Initializes an ElectricCar object with the provided specifications.

        Parameters:
            model (str): The model name of the electric car.
            total_sell (int): Total number of units sold.
            battery_capacity (float): The total capacity of the battery in kWh.
            battery_usable (float): The usable capacity of the battery in kWh.
            efficiency (float): The battery efficiency in %.
            energy_consumption (float): Energy consumption in Wh per km.
            driving_range (float): Maximum driving range on a full charge in km.
            charging_time (float): Time required to fully charge the car in minutes.
            charging_rate (float): Rate of charging in km per hour.
            max_charging_power (float): Maximum power at which the car can charge in kW.
            charge_power (float): Current power at which the car is charging in kW.
            cold_weather_consumption (float): Energy consumption in cold weather in Wh per km.
            mild_weather_consumption (float): Energy consumption in mild weather in Wh per km.
        """
        self.model = model
        self.total_sell = total_sell
        self.battery_capacity = battery_capacity
        self.battery_usable = battery_usable
        self.efficiency = efficiency
        self.energy_consumption = energy_consumption
        self.driving_range = driving_range
        self.charging_time = charging_time
        self.charging_rate = charging_rate
        self.max_charging_power = max_charging_power
        self.charge_power = charge_power
        self.cold_weather_consumption = cold_weather_consumption
        self.mild_weather_consumption = mild_weather_consumption

    def __repr__(self):
        """
        Returns a string representation of the ElectricCar object.

        Returns:
            str: A string indicating the electric car's model.
        """
        return f"<EVCar={self.model}>"
