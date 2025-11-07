from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

from grid.utils.constants import FORECAST_STEP, HISTORY_DAYS, POLY_DEGREE


def forecast_stepwise_mode(
        data: dict,
        current_time,
        key: str,
        horizon: int,
        weights=None,
        history_days: int = HISTORY_DAYS,
        step: int = FORECAST_STEP
) -> np.ndarray:
    """
    Forecast a step-like signal (e.g., charger_power) using a weighted average
    of past values observed at the same minute across multiple days.

    Parameters
    ----------
    data : dict
        Historical data indexed by datetime.
    current_time : datetime
        Start of the forecast horizon.
    key : str
        Attribute of the data object to forecast.
    horizon : int
        Number of minutes to forecast.
    weights : array-like, optional
        Weight per historical day (default: uniform).
    history_days : int
        Number of past days to include in averaging.
    step : int
        Discretization step (e.g., 150 kW).

    Returns
    -------
    np.ndarray
        Forecasted values (length = horizon), clipped to ≥ 0.
    """
    if weights is None:
        weights = np.ones(history_days)
    weights = np.array(weights)

    forecasts = []
    for i in range(horizon):
        minute_values = []
        weight_values = []

        for d in range(1, history_days + 1):
            past_time = current_time + timedelta(minutes=i) - timedelta(days=d)
            if past_time in data:
                val = getattr(data[past_time], key)
                minute_values.append(val)
                weight_values.append(weights[d - 1])

        if minute_values:
            avg = np.average(minute_values, weights=weight_values)
            rounded = int(np.round(avg / step)) * step
        else:
            rounded = 0  # fallback

        forecasts.append(max(0, rounded))

    return np.array(forecasts)


def forecast_polynomial_trend(
        data: dict,
        current_time,
        key: str,
        horizon: int,
        weights=None,
        history_days: int = HISTORY_DAYS,
        poly_degree: int = POLY_DEGREE
) -> np.ndarray:
    """
    Forecast a time-varying signal (e.g., wind, solar) using a polynomial
    regression fit to historical values observed at the same minute of the day.

    Parameters
    ----------
    data : dict
        Historical data indexed by datetime.
    current_time : datetime
        Start of the forecast horizon.
    key : str
        Attribute of the data object to forecast.
    horizon : int
        Number of minutes to forecast.
    weights : array-like, optional
        Weights for each historical day (default: uniform).
    history_days : int
        Number of past days to include.
    poly_degree : int
        Degree of the polynomial fit.

    Returns
    -------
    np.ndarray
        Forecasted values (length = horizon), clipped to ≥ 0.
    """
    day_minutes = 24 * 60
    start_minute = current_time.hour * 60 + current_time.minute
    steps = day_minutes - start_minute

    if weights is None:
        weights = np.ones(history_days)
    weights = np.array(weights)

    values_by_minute = [[] for _ in range(steps)]
    weight_indices = [[] for _ in range(steps)]

    for d in range(1, history_days + 1):
        day = (current_time - timedelta(days=d)).replace(hour=0, minute=0)
        for i in range(steps):
            dt = day + timedelta(minutes=start_minute + i)
            if dt in data:
                values_by_minute[i].append(getattr(data[dt], key))
                weight_indices[i].append(d - 1)

    X, y = [], []
    for i in range(steps):
        if values_by_minute[i]:
            v = np.array(values_by_minute[i])
            w = weights[np.array(weight_indices[i])]
            y.append(np.sum(v * w) / np.sum(w))
            X.append([i])

    if len(y) < poly_degree + 1:
        current_val = getattr(data[current_time], key) if current_time in data else 0
        return np.full(horizon, current_val)

    last_minute = steps - 1
    X.append([last_minute])
    y = np.append(y, 0)  # enforce drop to 0 at end of day
    X = np.array(X)

    current_val = getattr(data[current_time], key) if current_time in data else 0

    poly = PolynomialFeatures(degree=poly_degree, include_bias=True)
    X_poly = poly.fit_transform(X)[:, 1:]

    model = LinearRegression(fit_intercept=False)
    model.fit(X_poly, y - current_val)
    coef = model.coef_

    # Forecast
    X_future = np.arange(horizon).reshape(-1, 1)
    forecast_poly = poly.transform(X_future)[:, 1:]
    forecast = current_val + forecast_poly @ coef
    return np.clip(forecast, 0, None)
