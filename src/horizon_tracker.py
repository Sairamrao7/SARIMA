import numpy as np
import pandas as pd
from typing import List, Callable, Optional


class HorizonTracker:

    def __init__(self, mape_reliable_threshold: float = 10.0,
                 mape_directional_threshold: float = 20.0):
        self.reliable_thresh    = mape_reliable_threshold
        self.directional_thresh = mape_directional_threshold
    def track(
        self,
        area:        str,
        actuals:     np.ndarray,
        forecast_fn: Callable,     
        horizons:    List[int] = None,
        min_train:   int = 24,     
    ) -> dict:
        if horizons is None:
            horizons = [1, 3, 6, 12]

        actuals  = np.array(actuals, dtype=float)
        n        = len(actuals)
        max_h    = max(horizons)

        if n < min_train + max_h:
            return self._insufficient_result(area, n, min_train + max_h)

        horizon_results = {}
        for h in horizons:
            mapes = []
            # Walk forward: use each valid start point
            for start in range(min_train, n - h, h):
                actual_window = actuals[start:start + h]
                if len(actual_window) < h:
                    break
                try:
                    fc = np.array(forecast_fn(h), dtype=float)
                    if len(fc) >= h:
                        fc = fc[:h]
                        denom = np.where(np.abs(actual_window) < 1e-6, 1.0, np.abs(actual_window))
                        mape_h = float(np.mean(np.abs(actual_window - fc) / denom) * 100)
                        if np.isfinite(mape_h) and mape_h < 1000:
                            mapes.append(mape_h)
                except Exception:
                    continue

            horizon_results[h] = round(np.mean(mapes), 2) if mapes else None

        valid = {h: v for h, v in horizon_results.items() if v is not None}

        if len(valid) < 2:
            return self._insufficient_result(area, n, min_train + max_h)

        hs   = np.array(sorted(valid.keys()),  dtype=float)
        errs = np.array([valid[int(h)] for h in hs], dtype=float)
        decay_model = self._fit_exponential(hs, errs)

        base_mape = valid.get(min(valid.keys()), errs[0])
        halflife  = self._compute_halflife(decay_model, base_mape)

        reliable_horizon = None
        for h in sorted(valid.keys()):
            if valid[h] <= self.reliable_thresh:
                reliable_horizon = h

        if len(errs) >= 2:
            ratio = errs[-1] / max(errs[0], 1e-6)
            decay_class = ("fast"     if ratio > 4 else
                           "moderate" if ratio > 2 else "slow")
        else:
            decay_class = "unknown"

        horizon_details = []
        for h in sorted(valid.keys()):
            m = valid[h]
            horizon_details.append({
                "horizon":     h,
                "mape":        m,
                "usability":   ("operational" if m <= self.reliable_thresh else
                                "planning"    if m <= self.directional_thresh else
                                "directional_only"),
                "confidence":  max(0, round(100 - m, 1)),
            })

        recommendation = self._recommend(reliable_horizon, decay_class, halflife, valid)

        return {
            "area":               area,
            "horizon_mape":       {str(k): v for k, v in valid.items()},
            "horizon_details":    horizon_details,
            "accuracy_decay":     decay_class,
            "confidence_halflife": halflife,
            "reliable_horizon":   reliable_horizon,
            "decay_model":        decay_model,
            "horizons_evaluated": sorted(valid.keys()),
            "recommendation":     recommendation,
        }


    def _fit_exponential(self, hs: np.ndarray, errs: np.ndarray) -> dict:
        """Fit MAPE(h) = a * exp(b * h) via log-linear regression."""
        try:
            log_errs = np.log(np.maximum(errs, 1e-6))
            b, log_a = np.polyfit(hs, log_errs, 1)
            a = np.exp(log_a)
            return {"a": round(float(a), 4), "b": round(float(b), 4)}
        except Exception:
            return {"a": float(errs[0]) if len(errs) else 0.0, "b": 0.0}

    def _compute_halflife(self, model: dict, base_mape: float) -> Optional[int]:
        """Compute horizon h where fitted MAPE(h) = 2 * base_mape."""
        a, b = model["a"], model["b"]
        if b <= 0 or a <= 0:
            return None  
        target = 2 * max(base_mape, 1e-6)
        try:
            h = int(np.log(target / a) / b)
            return max(1, h) if h > 0 else None
        except Exception:
            return None

    def _recommend(self, reliable_h, decay_class, halflife, valid) -> str:
        if reliable_h is None:
            return "Model MAPE exceeds reliable threshold at all horizons. Use for directional planning only."
        msgs = [f"Reliable forecasting (MAPE < {self.reliable_thresh}%) up to {reliable_h} months."]
        if decay_class == "slow":
            msgs.append("Accuracy decays slowly — model is stable across the horizon.")
        elif decay_class == "moderate":
            msgs.append("Moderate accuracy decay. Beyond the reliable horizon, treat as directional.")
        else:
            msgs.append("Fast accuracy decay. Avoid relying on forecasts beyond the reliable horizon.")
        if halflife:
            msgs.append(f"Accuracy halves at approximately month {halflife}.")
        return " ".join(msgs)

    def _insufficient_result(self, area, n, needed) -> dict:
        return {
            "area": area,
            "horizon_mape": {},
            "horizon_details": [],
            "accuracy_decay": "unknown",
            "confidence_halflife": None,
            "reliable_horizon": None,
            "decay_model": {"a": 0, "b": 0},
            "horizons_evaluated": [],
            "recommendation": f"Insufficient data ({n} points, need {needed}). Cannot evaluate horizon accuracy.",
        }
