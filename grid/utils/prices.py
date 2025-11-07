from datetime import datetime

from grid.utils import HC_PRICE, HP_PRICE, SELL_PRICE

price_HC = HC_PRICE * (60 / 3600)  # Off-peak price (€/h)
price_HP = HP_PRICE * (60 / 3600)  # Peak price (€/h)
price_sell = SELL_PRICE * (60 / 3600)  # Sell-back price (€/h)


def cost_estimator(times: list[datetime], grid_power: list[float]) -> float:
    # Initialize total cost
    cost = 0

    # Loop through each timestep
    for i in range(len(times) - 1):
        current_time = times[i]
        power = grid_power[i]  # Grid power at current timestep

        # If importing energy from the grid (positive power)
        if power > 0:
            hour = current_time.hour
            # Determine if the time is in off-peak (HC) or peak (HP) period
            if (hour >= 22 or hour < 6) or (12 <= hour < 14):
                cost += power * price_HC
            else:
                cost += power * price_HP
        # If exporting energy to the grid (negative power)
        else:
            cost += power * price_sell  # power is negative → this adds a revenue

    return cost
