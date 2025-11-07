from datetime import datetime, timedelta

import numpy as np

from grid.rl_data_mapper import RLDataMapper
from grid.utils import BAT_DCH, BAT_SOC, BAT_SOC_INIT

HC_PERIODS = [(22, 6), (12, 14)]  # off-peak hours


def is_offpeak(hour):
    for start, end in HC_PERIODS:
        if start < end and start <= hour < end:
            return True
        elif start > end and (hour >= start or hour < end):
            return True
    return False


def solve_rule_based(data: dict[datetime, RLDataMapper], start: datetime, stop: datetime, debug: bool):
    # TODO fix
    start = start + timedelta(minutes=1)
    stop = stop - timedelta(minutes=1)
    # end TODO
    total_length = int((stop - start).total_seconds() // 60) + 1
    time = [start + timedelta(minutes=i) for i in range(total_length)]

    soc = np.zeros(total_length)
    lp_soc = np.zeros(total_length)
    battery_power = np.zeros(total_length)
    grid_power = np.zeros(total_length)
    charger_power = np.zeros(total_length)
    solar_power = np.zeros(total_length)
    wind_power = np.zeros(total_length)
    queue_size = np.zeros(total_length)

    last_soc = BAT_SOC_INIT

    for i, t in enumerate(time):
        if t not in data:
            raise ValueError(f"Time {t} not in data")
        d = data[t]
        charger_power[i] = d.charger_power
        solar_power[i] = d.solar_power
        wind_power[i] = 0
        queue_size[i] = d.queue_size
        lp_soc[i] = d.battery_soc

        net_load = charger_power[i] - solar_power[i]
        batt_p = 0

        # ----- règles basées sur l'heure -----
        h = t.hour + t.minute / 60

        if 0 <= h < 5.25 or 6 <= h < 13 or 14 <= h < 23:
            # Ne rien faire sauf compenser le net load
            if net_load > 0 and last_soc > 0.2 * BAT_SOC:
                batt_p = min(BAT_DCH, net_load)  # décharge pour compenser
            elif net_load < 0 and last_soc < BAT_SOC:
                batt_p = max(-BAT_DCH, net_load)  # charge pour absorber l'excédent
            else:
                batt_p = 0
        elif 5.25 <= h < 6 or 13 <= h < 14:
            # charge modérée
            if last_soc < BAT_SOC:
                batt_p = -BAT_DCH
        elif 23 <= h:
            # Fallback pour atteindre BAT_SOC_INIT à minuit
            t_rem = (stop - t).seconds / 60
            soc_min_reach = last_soc - BAT_DCH * (t_rem / 60)
            soc_max_reach = last_soc + BAT_DCH * (t_rem / 60)
            if soc_max_reach < BAT_SOC_INIT:
                target_soc = BAT_SOC_INIT - BAT_DCH * t_rem / 60
                batt_p = (last_soc - target_soc) * (3600 / 60)
            elif soc_min_reach > BAT_SOC_INIT:
                target_soc = BAT_SOC_INIT + BAT_DCH * t_rem / 60
                batt_p = (last_soc - target_soc) * (3600 / 60)
            else:
                # si on peut encore compenser avec net_load sans problème
                if net_load > 0 and last_soc > 0.2 * BAT_SOC:
                    batt_p = min(BAT_DCH, net_load)
                elif net_load < 0 and last_soc < BAT_SOC:
                    batt_p = max(-BAT_DCH, net_load)

        # clip puissance
        batt_p = np.clip(batt_p, -BAT_DCH, BAT_DCH)

        # mise à jour SOC
        new_soc = last_soc - batt_p * (1 / 60)
        new_soc = np.clip(new_soc, 0.2 * BAT_SOC, BAT_SOC)

        soc[i] = new_soc
        last_soc = new_soc

        battery_power[i] = batt_p
        grid_power[i] = net_load - batt_p

        if debug:
            print(f"{t} | SOC={soc[i]:.1f} | Batt={batt_p:.1f} | Grid={grid_power[i]:.1f}")

    return [time, queue_size, solar_power, wind_power, charger_power, battery_power, grid_power, soc, lp_soc]
