import csv
from datetime import datetime
from enum import Enum

import numpy as np

from grid.data_mapper import DataMapper
from grid.electric_car import ElectricCar
from grid.rl_data_mapper import RLDataMapper
from grid.utils import erase_file, file_exist, get_file_path

# Default folder for storing data files
DEFAULT_DATA_FOLDER = "data"


def check_file(csv_file: "CSVFile", data_folder: str = DEFAULT_DATA_FOLDER) -> bool:
    """
    Checks if the specified CSV file exists in the given data folder.

    Parameters:
        csv_file (CSVFile): An instance of `CSVFile` representing the file to check.
        data_folder (str): The folder where the file is expected to be found (default is 'data').

    Returns:
        bool: True if the file exists, False otherwise.
    """
    return file_exist(data_folder, csv_file.get_file_name())


def erase_if_exist(csv_file: "CSVFile", data_folder: str = DEFAULT_DATA_FOLDER) -> bool:
    """
    Deletes the specified CSV file from the given data folder if it exists.

    This function checks whether the file represented by the `csv_file` object exists
    in the specified data folder. If the file exists, it is deleted. If the file does not exist,
    no action is taken.

    Parameters:
        csv_file (CSVFile): An instance of `CSVFile` representing the file to be deleted.
        data_folder (str): The folder where the file is expected to be found
                           (default is `DEFAULT_DATA_FOLDER`).

    Returns:
        bool: True if the file existed and was successfully deleted,
              False if the file did not exist or could not be deleted.
    """
    if file_exist(data_folder, csv_file.get_file_name()):
        return erase_file(data_folder, csv_file.get_file_name())


def get_csv_path(csv_file: "CSVFile", data_folder: str = DEFAULT_DATA_FOLDER) -> str:
    """
    Constructs the full path of a CSV file located in the given data folder.

    Parameters:
        csv_file (CSVFile): An instance of `CSVFile` representing the file.
        data_folder (str): The folder where the file is stored (default is 'data').

    Returns:
        str: The full path to the CSV file.
    """
    return get_file_path(data_folder, csv_file.get_file_name())


def check_header(csv_file: "CSVFile") -> bool:
    """
    Validates the header of the specified CSV file against its expected column names.

    Parameters:
        csv_file (CSVFile): An instance of `CSVFile` representing the file.

    Returns:
        bool: True if the header matches the expected columns, False otherwise.
    """
    file_path = get_csv_path(csv_file)
    if not check_file(csv_file):
        print(f"| File not found: {file_path}")
        return False

    with open(file_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)  # Read the first row (header)

        if header == csv_file.expected_columns:
            return True
        else:
            print(f"Header mismatch: {header} != {csv_file.expected_columns}")


def read_sensor_data(csv_file: "CSVFile", sensor: str = "MWI35.41") -> dict[datetime, int]:
    """
    Reads sensor data from a CSV file and returns it as a dictionary with datetime keys.

    Parameters:
        csv_file (CSVFile): An instance of `CSVFile` representing the file.
        sensor (str): The name of the sensor to read data for (default is 'MWI35.41').

    Returns:
        dict[datetime, int]: A dictionary with timestamps as keys and sensor values as integers.
    """
    sensor_data = {}
    file_path = get_csv_path(csv_file)

    if not check_header(csv_file):
        exit(1)

    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=',')
        header = next(reader)  # Read the header row

        if sensor not in header:
            print(f"Sensor '{sensor}' not found in the header.")
            return sensor_data

        sensor_index = header.index(sensor)

        for row in reader:
            if len(row) != len(header):
                print(f"Skipping invalid row: {row}")
                continue

            try:
                horodate = datetime.fromisoformat(row[0]).replace(tzinfo=None)
                sensor_value = int(row[sensor_index])
                sensor_data[horodate] = sensor_value
            except Exception as e:
                print(f"Error processing row: {row}. Error: {e}")
                continue

    return sensor_data


def read_ev_cars() -> list[ElectricCar]:
    """
    Reads electric vehicle data from a predefined CSV file and returns it as a list of `ElectricCar` objects.

    Returns:
        list[ElectricCar]: A list of `ElectricCar` instances populated with data from the CSV file.
    """
    csv_file = CSVFile.EV
    ev_cars = []
    file_path = get_csv_path(csv_file)

    if not check_header(csv_file):
        exit(1)

    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=';')
        next(reader)  # Skip the header row

        for row in reader:
            try:
                ev_car = ElectricCar(
                    model=row[0],
                    total_sell=int(row[1]),
                    battery_capacity=float(row[2].replace(',', '.')),
                    battery_usable=float(row[3].replace(',', '.')),
                    efficiency=float(row[4].replace(',', '.')),
                    energy_consumption=float(row[5].replace(',', '.')),
                    driving_range=float(row[6].replace(',', '.')),
                    charging_time=float(row[7].replace(',', '.')),
                    charging_rate=float(row[8].replace(',', '.')),
                    max_charging_power=float(row[9].replace(',', '.')),
                    charge_power=float(row[10].replace(',', '.')),
                    cold_weather_consumption=float(row[11].replace(',', '.')),
                    mild_weather_consumption=float(row[12].replace(',', '.'))
                )
                ev_cars.append(ev_car)
            except Exception as e:
                print(f"Error processing row: {row}. Error: {e}")
                continue

    return ev_cars


def read_weather_data(csv_file: "CSVFile") -> dict[datetime, list[float]]:
    """
    Reads weather data from a specified CSV file and returns a dictionary with datetime as the key.

    Parameters:
        csv_file (CSVFile): Enum value representing the weather data CSV file to be read.

    Returns:
        dict[datetime, list[float]]: A dictionary where the keys are datetime objects (rounded to the hour),
        and the values are lists containing temperature, irradiance, and wind speed data.
    """
    weather_data = {}
    file_path = get_csv_path(csv_file)

    if not check_header(csv_file):
        exit(1)

    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=',')
        header = next(reader)  # Read the header row

        # Find the indices of the required columns
        time_index = header.index('time')
        temp_index = header.index('T2m')
        irradiance_index = header.index('Gb(i)')
        wind_index = header.index('WS10m')

        for row in reader:
            try:
                # Convert 'time' to datetime object
                time_str = row[time_index]
                weather_datetime = datetime.strptime(time_str, "%Y%m%d:%H%M")
                weather_datetime = weather_datetime.replace(minute=0)

                # Get temperature and irradiance values
                temperature = float(row[temp_index])  # Convert to float
                irradiance = float(row[irradiance_index])  # Convert to float
                wind = float(row[wind_index])  # Convert to float

                # Add to the dictionary
                weather_data[weather_datetime] = [temperature, irradiance, wind]

            except Exception as e:
                print(f"Error processing row: {row}. Error: {e}")
                continue

    return weather_data


def read_traffic_vector(start: datetime = None, stop: datetime = None) -> dict[datetime, DataMapper]:
    """
    Reads traffic data within a specified time range and returns a dictionary with datetime as the key.

    Parameters:
        start (datetime, optional): Start time for filtering the data. Defaults to None.
        stop (datetime, optional): Stop time for filtering the data. Defaults to None.

    Returns:
        dict[datetime, DataMapper]: A dictionary where the keys are datetime objects, and the values
        are `DataMapper` instances containing traffic-related metrics.
    """
    csv_file = CSVFile.DATASET
    # Create an empty dictionary to store the result
    data_dict = {}
    file_path = get_csv_path(csv_file)

    if not check_header(csv_file):
        exit(1)

    with open(file_path, mode='r', newline='', encoding='utf8') as f:
        reader = csv.reader(f, delimiter=',')
        next(reader)  # Skip the header row

        # Iterate through each row in the CSV
        for row in reader:
            # Extract the datetime from the first column
            date_str = row[0]
            date_obj = datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')  # Assuming the date is in this format

            # Skip rows outside the specified range
            if (start and date_obj < start) or (stop and date_obj > stop):
                continue

            # Create a DataMapper instance for the row
            data_mapper = DataMapper(
                temperature=float(row[1]),
                irradiance=float(row[2]),
                solar_power=float(row[3]),
                wind_speed=float(row[4]),
                wind_power=float(row[5]),
                model=row[6],
                soc=float(row[7]),
                battery_capacity=float(row[8]),
                charging_power=float(row[9])
            )

            # Store the DataMapper instance in the dictionary with the datetime as the key
            data_dict[date_obj] = data_mapper
    return data_dict


def read_linprog_vector(csv_file) -> dict[datetime, RLDataMapper]:
    """
        Reads linprog data and returns a dictionary with datetime as the key.

        Returns:
            dict[datetime, DataMapper]: A dictionary where the keys are datetime objects, and the values
            are `RLDataMapper` instances containing RL dataset metrics.
        """
    csv_file = csv_file
    # Create an empty dictionary to store the result
    data_dict = {}
    file_path = get_csv_path(csv_file)

    if not check_header(csv_file):
        exit(1)

    with open(file_path, mode='r', newline='', encoding='utf8') as f:
        reader = csv.reader(f, delimiter=',')
        next(reader)  # Skip the header row

        # Iterate through each row in the CSV
        for row in reader:
            # Extract the datetime from the first column
            date_str = row[0]
            date_obj = datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')  # Assuming the date is in this format

            # Create a DataMapper instance for the row
            data_mapper = RLDataMapper(
                irradiance=float(row[1]),
                solar_power=float(row[2]),
                wind_speed=float(row[3]),
                wind_power=float(row[4]),
                soc=float(row[5]),
                battery_capacity=float(row[6]),
                charging_power=float(row[7]),
                battery_power=float(row[8]),
                battery_soc=float(row[9]),
                queue_size=float(row[10]),
                charger_power=float(row[11])
            )

            # Store the DataMapper instance in the dictionary with the datetime as the key
            data_dict[date_obj] = data_mapper
    return data_dict


def write_ev_cars(ev_cars: list[ElectricCar]) -> None:
    """
    Updates or appends data about electric vehicles to a specified CSV file.

    Parameters:
        ev_cars (list[ElectricCar]): A list of `ElectricCar` instances containing vehicle data to be written.
    """
    csv_file = CSVFile.EV
    file_path = get_csv_path(csv_file)

    # Check if the file exists
    if not check_header(csv_file):
        exit(1)

    # Read the existing data from the CSV
    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)  # Read the header row
        existing_data = list(reader)  # Read all the rows

    # Create a dictionary from existing data, using the model as the key
    existing_data_dict = {row[0]: row for row in existing_data}

    # Update the dictionary with the new data or add new models
    for car in ev_cars:
        car_values = [
            car.model,
            str(car.total_sell),
            str(car.battery_capacity).replace('.', ','),  # Convert float to string and replace dot with comma
            str(car.battery_usable).replace('.', ','),
            str(car.efficiency).replace('.', ','),
            str(car.energy_consumption).replace('.', ','),
            str(car.driving_range).replace('.', ','),
            str(car.charging_time).replace('.', ','),
            str(car.charging_rate).replace('.', ','),
            str(car.max_charging_power).replace('.', ','),
            str(car.charge_power).replace('.', ','),
            str(car.cold_weather_consumption).replace('.', ','),
            str(car.mild_weather_consumption).replace('.', ',')
        ]

        # Update the model if it exists, or add a new entry
        existing_data_dict[car.model] = car_values  # Add new entry

    # Convert the dictionary back into a list of rows
    updated_data = [header] + list(existing_data_dict.values())

    # Write the updated data back to the CSV file
    with open(file_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerows(updated_data)  # Write all updated data


def write_traffic_vector(traffic_vector: np.ndarray) -> None:
    """
    Writes traffic vector data to a specified CSV file.

    Parameters:
        traffic_vector (np.ndarray): A NumPy array containing traffic data to be saved.
    """
    csv_file = CSVFile.DATASET
    file_path = get_csv_path(csv_file)

    # Check if the file exists
    # if not check_header(csv_file):
    #    exit(1)

    with open(file_path, mode='w', newline='', encoding='utf8') as file:
        writer = csv.writer(file, delimiter=',')

        # Write the header row
        header = csv_file.expected_columns
        writer.writerow(header)

        # Write the data rows
        for row in traffic_vector:
            writer.writerow(row)

        print(f"Traffic vector data saved to {file_path}")


def write_append_linprog_solution(linprog_vector: np.ndarray) -> None:
    """
    Writes linprog vector data to a specified CSV file.

    Parameters:
        linprog_vector (np.ndarray): A NumPy array containing data to be saved.
    """
    csv_file = CSVFile.LIN_PROG_SOL
    file_path = get_csv_path(csv_file)

    exist = check_header(csv_file)
    with open(file_path, mode='a' if exist else 'w', newline='', encoding='utf8') as file:
        writer = csv.writer(file, delimiter=',')

        # Write the header row if it's the first time
        if not exist:
            header = csv_file.expected_columns
            writer.writerow(header)

        # Write the data rows
        for row in linprog_vector:
            writer.writerow(row)

        print(f"|  ↪ Linear programming solution saved to file...")


class CSVFile(Enum):
    """
    Enum for defining and managing CSV files and their expected column structures.

    Attributes:
        filename (str): The base name of the CSV file.
        expected_columns (list[str]): List of column names expected in the CSV file.
    """

    DATASET = ("RES_DATASET",
               ["Time", "Temperature (deg)", "Irradiance (W/m^2)", "Solar power (kW)", "Wind (m/s)", "Wind power (kW)",
                "Model", "SOC (kW.h)", "Battery capacity (kW.h)", "Charging power (kW)"])
    EV = ("VEHICLES_FR",
          [
              'Manufactured EV model;Total sell;Battery capacity (kWh);Battery usable (kWh);Battery efficiency (%);Energy consumption WLTP (Wh/km);Driving range per charge WLTP (km);Charging time (min);Charging rate (km/h);Max charging power (kW);Charge power (kW);Cold weather energy consumption (Wh/km);Mild weather energy consumption (Wh/km)'])
    LIN_PROG_SOL = ("RES_LIN_PROG_SOLUTION",
                    ["Time", "Irradiance (W/m^2)", "Solar power (kW)", "Wind (m/s)", "Wind power (kW)", "NV SOC (kW.h)", "NV battery capacity (kW.h)", "NV charging power (kW)", "Battery power (kW)", "Battery SOC (kW.h)", "Vehicle in queue",
                     "Charger power (kW)"])
    LIN_PROG_SOL_EVAL = ("LIN_PROG_SOLUTION_EVAL",
                         ["Time", "Irradiance (W/m^2)", "Solar power (kW)", "Wind (m/s)", "Wind power (kW)", "NV SOC (kW.h)", "NV battery capacity (kW.h)", "NV charging power (kW)", "Battery power (kW)", "Battery SOC (kW.h)", "Vehicle in queue",
                          "Charger power (kW)"])
    TRAFFIC_2019 = ("DATA_2019",
                    ['Horodate', 'MWI35.41', 'MWI35.42', 'Moyenne', 'Somme'])
    TRAFFIC_2021 = ("DATA_2021",
                    ['Horodate', 'MWI35.41', 'MWI35.42', 'Moyenne', 'Somme'])
    TRAFFIC_2022 = ("DATA_2022",
                    ['Horodate', 'MWI35.41', 'MWI35.42', 'Moyenne', 'Somme'])
    TRAFFIC_2023 = ("DATA_2023",
                    ['Horodate', 'MWI35.41', 'MWI35.42', 'Moyenne', 'Somme'])
    WEATHER_2019 = ("WEATHER_2019",
                    ['time', 'Gb(i)', 'Gd(i)', 'Gr(i)', 'H_sun', 'T2m', 'WS10m', 'Int'])
    WEATHER_2021 = ("WEATHER_2021",
                    ['time', 'Gb(i)', 'Gd(i)', 'Gr(i)', 'H_sun', 'T2m', 'WS10m', 'Int'])
    WEATHER_2022 = ("WEATHER_2022",
                    ['time', 'Gb(i)', 'Gd(i)', 'Gr(i)', 'H_sun', 'T2m', 'WS10m', 'Int'])
    WEATHER_2023 = ("WEATHER_2023",
                    ['time', 'Gb(i)', 'Gd(i)', 'Gr(i)', 'H_sun', 'T2m', 'WS10m', 'Int'])

    def __init__(self, filename, expected_columns):
        """
        Initializes a CSVFile enum entry.

        Parameters:
            filename (str): The name of the CSV file.
            expected_columns (list[str]): List of expected column headers in the file.
        """
        self.filename = filename
        self.expected_columns = expected_columns

    def get_file_name(self) -> str:
        """
        Gets the complete file name for the CSV file.

        Returns:
            str: The file name with a `.csv` extension.
        """
        return f"{self.filename}.csv"
