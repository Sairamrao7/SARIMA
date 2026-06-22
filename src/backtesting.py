import numpy as np
from src.metrics import rmse, mape, r2


def rolling_backtest(y_true, forecast_fn, horizon=12):

    rmse_scores = []
    mape_scores = []
    r2_scores = []

    total_len = len(y_true)

    for start in range(0, total_len - horizon, horizon):
        actual = y_true[start + horizon: start + 2 * horizon]

        if len(actual) < horizon:
            break

        forecast = forecast_fn(horizon)
        forecast = np.array(forecast, dtype=float)
        actual = np.array(actual, dtype=float)

        rmse_scores.append(rmse(actual, forecast))
        mape_scores.append(mape(actual, forecast))
        r2_scores.append(r2(actual, forecast))

    if not rmse_scores:
        return {"rmse_mean": 0.0, "mape_mean": 0.0, "r2_mean": 0.0, "rmse": [], "mape": [], "r2": []}

    return {
        "rmse": rmse_scores,
        "mape": mape_scores,
        "r2": r2_scores,
        "rmse_mean": float(np.mean(rmse_scores)),
        "mape_mean": float(np.mean(mape_scores)),
        "r2_mean": float(np.mean(r2_scores)),
    }
