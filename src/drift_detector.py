import numpy as np
import pandas as pd
import os
import json
from datetime import datetime


class DriftDetector:

    def __init__(self, window_size: int = 12, sigma_threshold: float = 2.0,
                 min_windows: int = 3):
        self.window_size   = window_size
        self.sigma_thresh  = sigma_threshold
        self.min_windows   = min_windows 
    def detect(self, area: str, actuals: np.ndarray, fitted: np.ndarray) -> dict:
        actuals = np.array(actuals, dtype=float)
        fitted  = np.array(fitted,  dtype=float)

        n = len(actuals)
        ws = self.window_size

        if n < ws * self.min_windows:
            return self._no_data_result(area, n)

        windows = []
        start = 0
        while start + ws <= n:
            a_win = actuals[start:start + ws]
            f_win = fitted [start:start + ws]

            denom = np.where(np.abs(a_win) < 1e-6, 1.0, np.abs(a_win))
            mape_w = float(np.mean(np.abs(a_win - f_win) / denom) * 100)
            windows.append({ "start": start, "end": start + ws - 1, "mape": round(mape_w, 3) })
            start += ws

        if len(windows) < self.min_windows:
            return self._no_data_result(area, n)

        errors = np.array([w["mape"] for w in windows])
        half = max(1, len(errors) // 2)
        baseline_errors = errors[:half]
        baseline_mean   = float(np.mean(baseline_errors))
        baseline_std    = float(np.std(baseline_errors)) if len(baseline_errors) > 1 else baseline_mean * 0.1
        threshold       = baseline_mean + self.sigma_thresh * baseline_std

        recent_errors   = errors[half:]
        recent_mean     = float(np.mean(recent_errors))

        drift_detected  = recent_mean > threshold
        alert_idx       = None

        for i, e in enumerate(errors[half:], start=half):
            if e > threshold:
                alert_idx = windows[i]["start"]
                break

        drift_type = self._classify_drift(errors, half)
        change_pct = ((recent_mean - baseline_mean) / max(baseline_mean, 1e-6)) * 100
        severity   = self._severity(change_pct, drift_detected)
        recommendation = self._recommend(drift_detected, drift_type, severity)

        return {
            "area":            area,
            "drift_detected":  drift_detected,
            "drift_type":      drift_type,
            "severity":        severity,
            "baseline_error":  round(baseline_mean, 3),
            "recent_error":    round(recent_mean, 3),
            "change_pct":      round(change_pct, 1),
            "threshold":       round(threshold, 3),
            "sigma_threshold": self.sigma_thresh,
            "recommendation":  recommendation,
            "windows":         windows,
            "alert_month":     alert_idx,
            "n_windows":       len(windows),
            "checked_at":      datetime.utcnow().isoformat(),
        }

    def _classify_drift(self, errors: np.ndarray, split: int) -> str:
        if len(errors) < 3:
            return "unknown"
        if len(errors) >= 2 and errors[-1] > errors[-2] * 2.5:
            return "sudden_spike"
        if len(errors) >= 3 and all(errors[-3+i] <= errors[-2+i] for i in range(2)):
            return "gradual_degradation"
        recent = errors[split:]
        baseline = errors[:split]
        if len(recent) >= 2 and np.std(recent) > np.std(baseline) * 2:
            return "increased_variance"

        if np.mean(recent) > np.mean(baseline) * 1.5:
            return "level_shift"

        return "none"

    def _severity(self, change_pct: float, drift_detected: bool) -> str:
        if not drift_detected:
            return "none"
        if change_pct < 50:
            return "low"
        if change_pct < 150:
            return "medium"
        if change_pct < 300:
            return "high"
        return "critical"

    def _recommend(self, detected: bool, drift_type: str, severity: str) -> str:
        if not detected:
            return "Model performing within expected range. No action required."
        if severity == "critical":
            return "CRITICAL: Immediate retraining required. Model accuracy has severely degraded."
        if drift_type == "sudden_spike":
            return "Sudden spike detected. Check for data quality issue or external shock event. Consider retraining."
        if drift_type == "gradual_degradation":
            return "Gradual performance decay. Structural change in load pattern likely. Schedule retraining."
        if drift_type == "level_shift":
            return "Mean load level has shifted. SARIMA seasonal baseline needs recalibration."
        if drift_type == "increased_variance":
            return "Load variability has increased. Review recent data for irregular events."
        return "Performance degradation detected. Recommend reviewing data quality and retraining."

    def _no_data_result(self, area: str, n: int) -> dict:
        return {
            "area": area,
            "drift_detected": False,
            "drift_type": "insufficient_data",
            "severity": "none",
            "baseline_error": 0.0,
            "recent_error": 0.0,
            "change_pct": 0.0,
            "recommendation": f"Not enough data ({n} points). Need at least {self.window_size * self.min_windows} points.",
            "windows": [],
            "alert_month": None,
            "n_windows": 0,
            "checked_at": datetime.utcnow().isoformat(),
        }

def run_drift_detection_batch(df, sarima_trainer, output_dir="reports"):

    import pickle

    os.makedirs(output_dir, exist_ok=True)
    detector = DriftDetector()
    results  = []

    areas = df["area"].unique()
    print(f"\nRunning drift detection for {len(areas)} areas...\n")

    for area in sorted(areas):
        try:
            model_path = f"models/sarima/{area}.pkl"
            if not os.path.exists(model_path):
                print(f"  {area}: skipped (no model)")
                continue

            with open(model_path, "rb") as f:
                model = pickle.load(f)

            area_df = df[df["area"] == area].sort_values("date")
            actuals = area_df["value"].values.astype(float)
            fitted  = model.fittedvalues.values.astype(float)

            min_len = min(len(actuals), len(fitted))
            actuals = actuals[-min_len:]
            fitted  = fitted[-min_len:]

            result = detector.detect(area, actuals, fitted)
            results.append(result)

            status = f"[{result['severity'].upper()}]" if result["drift_detected"] else "[OK]"
            print(f"  {area}: {status} — {result['recommendation'][:60]}...")

        except Exception as e:
            print(f"  {area}: error — {e}")

    out_path = os.path.join(output_dir, "drift_report.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    drifted = [r for r in results if r["drift_detected"]]
    print(f"\nDrift detection complete.")
    print(f"  Drift detected: {len(drifted)} / {len(results)} areas")
    print(f"  Report saved to: {out_path}")

    return results


if __name__ == "__main__":
    from src.data_loader import load_monthly_data
    from src.preprocessing import preprocess_data
    from src.sarima_model import SarimaTrainer

    df = load_monthly_data("data/processed/monthly_data.csv")
    df = preprocess_data(df)
    run_drift_detection_batch(df, SarimaTrainer())
