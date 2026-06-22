import os
import pickle
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings("ignore")


def _clean_series_anomalies(series: pd.Series) -> pd.Series:
    s = series.copy().astype(float)
    n = len(s)
    if n < 12:
        return s
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1

    if iqr < 1e-6:
        return s

    lower = q1 - 2.0 * iqr
    upper = q3 + 2.0 * iqr
    anomaly_mask = (s < lower) | (s > upper)
    if isinstance(s.index, pd.DatetimeIndex):
        for month in range(1, 13):
            month_mask = s.index.month == month
            month_vals = s[month_mask]
            if len(month_vals) < 2:
                continue
            m_mean = month_vals.mean()
            m_std  = month_vals.std()
            if m_std < 1e-6:
                continue
            seasonal_outliers = (month_vals - m_mean).abs() > 3.0 * m_std
            anomaly_mask[month_mask] = anomaly_mask[month_mask] | seasonal_outliers.values

    n_flagged = anomaly_mask.sum()
    if n_flagged == 0:
        return s
    s_clean = s.copy()
    s_clean[anomaly_mask] = np.nan
    s_clean = s_clean.interpolate(method="linear")
    s_clean = s_clean.ffill().bfill() 

    return s_clean


class SarimaTrainer:

    BASE_CONFIGS = [
        (1, 1, 1),
        (2, 1, 2),
        (1, 1, 2),
        (0, 1, 1),
        (1, 0, 1), 
        (2, 1, 1),  
    ]
    SEASONAL_ORDERS = [
        (1, 1, 1, 12),
        (0, 1, 1, 12),
    ]

    def __init__(self):
        os.makedirs("models/sarima", exist_ok=True)

    def train_area(self, df, area, is_drift_area: bool = False):
        series = df[df["area"] == area].copy()
        series["date"] = pd.to_datetime(series["date"])
        series = series.set_index("date")
        series = series["value"].asfreq("MS")
        series = series.astype(float)
        n_before = series.isna().sum()
        series_clean = _clean_series_anomalies(series)
        n_flagged = (series != series_clean).sum()
        if n_flagged > 0:
            print(f"    [anomaly-clean] {n_flagged} values replaced for {area}")
        series_clean = series_clean.ffill().bfill()
        seasonal_orders = self.SEASONAL_ORDERS if is_drift_area else [self.SEASONAL_ORDERS[0]]
        configs = self.BASE_CONFIGS

        best_aic   = float("inf")
        best_model = None
        best_cfg   = None

        for s_order in seasonal_orders:
            for order in configs:
                try:
                    model = SARIMAX(
                        series_clean,
                        order=order,
                        seasonal_order=s_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False, maxiter=300)  

                    if model.aic < best_aic:
                        best_aic   = model.aic
                        best_model = model
                        best_cfg   = (order, s_order)

                except Exception:
                    continue

        if best_model is None:
            raise Exception(f"No valid SARIMA model fitted for area: {area}")

        print(f"    [best config] order={best_cfg[0]} seasonal={best_cfg[1]} AIC={best_aic:.1f}")
        with open(f"models/sarima/{area}.pkl", "wb") as f:
            pickle.dump(best_model, f)
        residuals = best_model.resid
        residuals.to_csv(f"models/sarima/{area}_residuals.csv")

    def load_model(self, area):
        path = f"models/sarima/{area}.pkl"
        if not os.path.exists(path):
            raise FileNotFoundError(f"SARIMA model not found: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
