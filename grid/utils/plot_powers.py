from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from grid.utils import BAT_SOC


def plot_powers(name: str, date: datetime, times: list[datetime], grid_power: list[float], solar_power: list[float], battery_power: list[float], chargers_power: list[float], soc: list[float], lp_soc: list[float] = None, save: bool = False) -> None:
    font_size = 16
    line_width = 2

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    # First plot: Battery power
    axes[0].plot(times, grid_power, label="grid", linewidth=line_width)
    axes[0].plot(times, solar_power, label="solar", linewidth=line_width)
    axes[0].plot(times, battery_power, label="battery", linewidth=line_width, color='#ec431b')
    axes[0].plot(times, chargers_power, label="chargers", linewidth=line_width)
    axes[0].set_ylabel('Power (kW)', fontsize=font_size - 2)
    axes[0].set_title(f"Power Distribution on {date.strftime('%Y-%m-%d')}", fontsize=font_size)

    # Second plot: Battery SOC
    axes[1].set_title("Battery SOC during time", fontsize=font_size)
    if lp_soc is not None:
        axes[1].plot(times, [e / BAT_SOC * 100 for e in lp_soc], label="linprog", linewidth=line_width, color='tab:gray')
        axes[1].set_title(f"{name} vs linprog battery SOC over time", fontsize=font_size)
    axes[1].plot(times, [e / BAT_SOC * 100 for e in soc], label=f"{name}", linewidth=line_width, color='#ec431b')
    axes[1].set_ylabel('Battery SOC (%)', fontsize=font_size - 2)

    for ax in axes:
        ax.legend(loc='upper left', fontsize=font_size - 3)
        ax.set_xlabel('Time (h)', fontsize=font_size - 2)
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H'))
        ax.tick_params(axis='x', labelsize=font_size - 2)
        ax.tick_params(axis='y', labelsize=font_size - 2)

    fig.tight_layout()
    if save:
        fig.savefig(f"{name if name is not None else "powers"}.pdf", bbox_inches='tight')
    plt.show()
