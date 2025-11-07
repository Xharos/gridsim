import math as ma

POWER_CHARGING_THRESHOLD = 150
RHO = 1.225  # Air density [kg/m³] (standard at sea level)
R = 11.4  # Turbine blade length [m]
A_TURB = ma.pi * R ** 2  # Swept area of a turbine blade [m²]
CP = 0.4  # Power coefficient (example value, adjust as needed)
V_CUT_IN = 2  # Cut-in wind speed [m/s]
V_RATED = 10  # Rated wind speed [m/s]
V_CUT_OUT = 20  # Cut-out wind speed [m/s]
P_RATED = 62.5  # Rated power per turbine [kW] (example value, adjust as needed)
NUM_TURBINES = 2.5  # Number of turbines
A_SOLAR = 510  # Solar panel area [m^2]
TEMP_THRESHOLD = 12  # Car consumption threshold

BAT_SOC = 510  # Battery capacity in [kW.h]
BAT_SOC_INIT = BAT_SOC / 2  # Battery initial capacity in [kW.h]
BAT_DCH = 375  # Battery dis/charging threshold [kW]
BAT_MIN_SOC = 0.2 * BAT_SOC

HP_PRICE = 0.2121  # Peak price (hours 06:00 - 12:00 and 14:00 - 22:00) [€]
HC_PRICE = 0.1758  # Off-peak price (hours 22:00 - 06:00 and 12:00 - 14:00) [€]
SELL_PRICE = 0.0765  # Sell price [€]

HISTORY_DAYS = 4
FORECAST_STEP = 50
POLY_DEGREE = 7
