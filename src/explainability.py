import numpy as np
import pandas as pd
from typing import Optional


class ForecastExplainer:
    MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    def explain(
        self,
        area:             str,
        actuals:          np.ndarray,
        sarima_forecast:  np.ndarray,
        lstm_correction:  np.ndarray,
        start_month:      int = 1,
        sarima_model      = None,  
    ) -> dict:

        actuals          = np.array(actuals,         dtype=float)
        sarima_forecast  = np.array(sarima_forecast, dtype=float)
        lstm_correction  = np.array(lstm_correction, dtype=float)
        horizon          = len(sarima_forecast)
        total_forecast   = sarima_forecast + lstm_correction

        month_labels = [self.MONTHS[(start_month - 1 + i) % 12] for i in range(horizon)]
        cal_months   = [(start_month - 1 + i) % 12 + 1 for i in range(horizon)]
        if len(actuals) >= 12:
            trend_window = actuals[-min(len(actuals), 36):]
            x = np.arange(len(trend_window))
            slope, intercept = np.polyfit(x, trend_window, 1)
            base_level  = intercept + slope * len(trend_window)
            trend_values = np.array([base_level + slope * i for i in range(horizon)])
        else:
            trend_values = np.full(horizon, np.mean(actuals))
            slope = 0.0
        monthly_means = {}
        if len(actuals) >= 24 and isinstance(actuals, np.ndarray):
            # Use last 2-4 years to avoid mixing old/new patterns
            n_years = min(4, len(actuals) // 12)
            recent  = actuals[-n_years * 12:]
            for mo in range(1, 13):
                idx = [(mo - 1 + k * 12) for k in range(n_years) if (mo - 1 + k * 12) < len(recent)]
                if idx:
                    monthly_means[mo] = float(np.mean(recent[idx]))
        
        overall_mean = float(np.mean(actuals)) if len(actuals) > 0 else 1.0
        seasonal_factors = {}
        for mo in range(1, 13):
            if mo in monthly_means and overall_mean > 1e-6:
                seasonal_factors[mo] = monthly_means[mo] - overall_mean
            else:
                seasonal_factors[mo] = 0.0

        seasonal_values = np.array([seasonal_factors.get(m, 0.0) for m in cal_months])
        baseline_forecast = trend_values + seasonal_values
        sarima_ar_correction = sarima_forecast - baseline_forecast
        reconstructed = trend_values + seasonal_values + sarima_ar_correction + lstm_correction

        dominant = []
        for i in range(horizon):
            parts = {
                "trend":    abs(float(trend_values[i] - overall_mean)),
                "seasonal": abs(float(seasonal_values[i])),
                "sarima_ar":abs(float(sarima_ar_correction[i])),
                "lstm":     abs(float(lstm_correction[i])),
            }
            dominant.append(max(parts, key=parts.get))

        total_variation = max(1e-6, float(np.sum(np.abs(total_forecast - np.mean(total_forecast)))))
        sarima_var  = float(np.sum(np.abs(sarima_forecast - np.mean(sarima_forecast))))
        lstm_var    = float(np.sum(np.abs(lstm_correction)))
        sarima_share = min(100.0, sarima_var / total_variation * 100)
        lstm_share   = min(100.0, lstm_var  / total_variation * 100)

        narrative = self._build_narrative(
            area, sarima_share, lstm_share, dominant, slope, actuals
        )

        seasonal_contrib = float(np.sum(np.abs(seasonal_values))) / total_variation * 100
        trend_contrib    = float(np.sum(np.abs(trend_values - overall_mean))) / total_variation * 100
        ar_contrib       = float(np.sum(np.abs(sarima_ar_correction))) / total_variation * 100
        lstm_contrib     = lstm_share

        total_contribs = seasonal_contrib + trend_contrib + ar_contrib + lstm_contrib
        norm = total_contribs / 100 if total_contribs > 0 else 1.0

        feature_importance = [
            {"component": "Seasonal pattern",       "pct": round(seasonal_contrib / norm, 1), "color": "#6366f1"},
            {"component": "Long-run trend",         "pct": round(trend_contrib    / norm, 1), "color": "#06b6d4"},
            {"component": "SARIMA short-run adj",   "pct": round(ar_contrib       / norm, 1), "color": "#16a34a"},
            {"component": "LSTM residual correction","pct": round(lstm_contrib    / norm, 1), "color": "#f59e0b"},
        ]

        return {
            "area":           area,
            "months":         month_labels,
            "components": {
                "trend":      [round(float(v), 2) for v in trend_values],
                "seasonal":   [round(float(v), 2) for v in seasonal_values],
                "sarima_ar":  [round(float(v), 2) for v in sarima_ar_correction],
                "lstm":       [round(float(v), 2) for v in lstm_correction],
                "total":      [round(float(v), 2) for v in total_forecast],
            },
            "dominant_driver":  dominant,
            "sarima_share_pct": round(sarima_share, 1),
            "lstm_share_pct":   round(lstm_share,   1),
            "feature_importance": feature_importance,
            "trend_direction":  ("upward"   if slope > 0.5 else
                                 "downward" if slope < -0.5 else "flat"),
            "trend_slope_mw_per_month": round(float(slope), 3),
            "narrative":       narrative,
        }

    def _build_narrative(self, area, sarima_share, lstm_share, dominant,
                          slope, actuals) -> str:
        top_driver = max(set(dominant), key=dominant.count)
        driver_pct = dominant.count(top_driver) / len(dominant) * 100

        lines = []

        if top_driver == "seasonal":
            lines.append(f"{area}: Monthly load is primarily driven by seasonal patterns "
                          f"({driver_pct:.0f}% of months), reflecting recurring yearly demand cycles.")
        elif top_driver == "trend":
            direction = "growing" if slope > 0 else "declining"
            lines.append(f"{area}: Long-run load trend is the dominant factor "
                          f"({driver_pct:.0f}% of months). Load is {direction} at "
                          f"{abs(slope):.1f} MW/month.")
        elif top_driver == "sarima_ar":
            lines.append(f"{area}: Short-run autoregressive adjustments dominate "
                          f"({driver_pct:.0f}% of months), suggesting strong month-to-month momentum.")
        else:
            lines.append(f"{area}: LSTM nonlinear corrections are the primary driver "
                          f"({driver_pct:.0f}% of months), indicating complex patterns "
                          "beyond the statistical model's reach.")

        if lstm_share < 5:
            lines.append("LSTM correction is minimal — SARIMA is handling the data well.")
        elif lstm_share < 15:
            lines.append(f"LSTM contributes {lstm_share:.0f}% of forecast variation, providing "
                          "useful nonlinear correction.")
        else:
            lines.append(f"LSTM is contributing {lstm_share:.0f}% of variation — unusually high. "
                          "Monitor for potential instability.")

        if abs(slope) > 2:
            direction = "increasing" if slope > 0 else "decreasing"
            lines.append(f"Underlying trend: load is {direction} at {abs(slope):.1f} MW/month "
                          f"({abs(slope*12):.0f} MW/year).")

        return " ".join(lines)
