import numpy as np
import pandas as pd
import os
import json
from datetime import datetime


class AnomalyDetector:

    def __init__(self, z_thresh: float = 2.5, seasonal_z_thresh: float = 2.0,
                 collective_window: int = 3, collective_thresh: float = 1.8):
        self.z_thresh         = z_thresh
        self.seasonal_z_thresh = seasonal_z_thresh
        self.collective_window = collective_window
        self.collective_thresh = collective_thresh

    def detect(self, series: pd.Series, area: str = "") -> dict:
        values = np.array(series, dtype=float)
        n = len(values)

        if n < 12:
            return self._short_result(area, n)

        anomalies = []
        rolling_median = pd.Series(values).rolling(12, min_periods=6, center=True).median().values
        residuals = values - rolling_median
        mad = np.median(np.abs(residuals))
        mad_std = mad * 1.4826
        if mad_std < 1e-6:
            mad_std = np.std(residuals) + 1e-6

        z_scores = np.abs(residuals) / mad_std

        for i, z in enumerate(z_scores):
            if z >= self.z_thresh and np.isfinite(z):
                direction = "above" if values[i] > (rolling_median[i] if np.isfinite(rolling_median[i]) else np.median(values)) else "below"
                pct_dev = abs(values[i] - rolling_median[i]) / max(abs(rolling_median[i]), 1) * 100
                anomalies.append({
                    "index":    int(i),
                    "value":    round(float(values[i]), 2),
                    "z_score":  round(float(z), 2),
                    "type":     "point",
                    "severity": self._severity_from_z(z),
                    "context":  f"Index {i}: {pct_dev:.0f}% {direction} rolling median",
                })

        if isinstance(series.index, pd.DatetimeIndex):
            months = series.index.month
            for m in range(1, 13):
                mask = months == m
                month_vals = values[mask]
                if len(month_vals) < 2:
                    continue
                m_median = np.median(month_vals)
                m_mad    = np.median(np.abs(month_vals - m_median)) * 1.4826
                if m_mad < 1e-6:
                    m_mad = np.std(month_vals) + 1e-6

                for idx, val in zip(np.where(mask)[0], month_vals):
                    sz = abs(val - m_median) / m_mad
                    if sz >= self.seasonal_z_thresh:
                        # Don't double-count already flagged
                        already = any(a["index"] == int(idx) for a in anomalies)
                        if not already:
                            anomalies.append({
                                "index":    int(idx),
                                "value":    round(float(val), 2),
                                "z_score":  round(float(sz), 2),
                                "type":     "seasonal",
                                "severity": self._severity_from_z(sz),
                                "context":  f"Month {m}: {sz:.1f}σ from typical month-of-year value",
                            })
        consec = 0
        streak_start = None
        for i, z in enumerate(z_scores):
            if np.isfinite(z) and z >= self.collective_thresh:
                if consec == 0:
                    streak_start = i
                consec += 1
            else:
                if consec >= self.collective_window:
                    anomalies.append({
                        "index":    int(streak_start),
                        "value":    round(float(np.mean(values[streak_start:streak_start+consec])), 2),
                        "z_score":  round(float(np.mean(z_scores[streak_start:streak_start+consec])), 2),
                        "type":     "sustained",
                        "severity": "medium",
                        "context":  f"Sustained deviation across {consec} consecutive months (idx {streak_start}–{streak_start+consec-1})",
                    })
                consec = 0
                streak_start = None
        anomalies.sort(key=lambda a: a["index"])
        rate = len(anomalies) / n * 100
        quality = ("Excellent" if rate < 2 else
                   "Good"      if rate < 5 else
                   "Moderate"  if rate < 10 else "Poor")

        rec = self._recommend(anomalies, quality, n)

        return {
            "area":                area,
            "n_points":            n,
            "n_anomalies":         len(anomalies),
            "anomaly_rate_pct":    round(rate, 2),
            "data_quality":        quality,
            "anomalies":           anomalies,
            "recommended_action":  rec,
            "by_type": {
                "point":     sum(1 for a in anomalies if a["type"] == "point"),
                "seasonal":  sum(1 for a in anomalies if a["type"] == "seasonal"),
                "sustained": sum(1 for a in anomalies if a["type"] == "sustained"),
            },
            "checked_at": datetime.utcnow().isoformat(),
        }
    def _severity_from_z(self, z: float) -> str:
        if z >= 5.0: return "critical"
        if z >= 3.5: return "high"
        if z >= 2.5: return "medium"
        return "low"

    def _recommend(self, anomalies: list, quality: str, n: int) -> str:
        n_a = len(anomalies)
        if n_a == 0:
            return "No anomalies detected. Data quality is clean. Safe to train."
        critical = [a for a in anomalies if a["severity"] == "critical"]
        if critical:
            return f"{len(critical)} critical anomaly/anomalies found. Investigate before training — may cause biased model."
        if quality == "Poor":
            return f"{n_a} anomalies in {n} points ({n_a/n*100:.1f}%). Consider interpolation or data review before training."
        if quality == "Moderate":
            return f"{n_a} anomalies detected. Review flagged months. IQR clipping in preprocessing will handle most cases."
        return f"{n_a} minor anomaly/anomalies flagged. Preprocessing will clip these. Training should proceed normally."

    def _short_result(self, area: str, n: int) -> dict:
        return {
            "area": area, "n_points": n, "n_anomalies": 0,
            "anomaly_rate_pct": 0.0, "data_quality": "Insufficient",
            "anomalies": [], "by_type": {"point":0,"seasonal":0,"sustained":0},
            "recommended_action": f"Only {n} data points. Need at least 12 for anomaly detection.",
            "checked_at": datetime.utcnow().isoformat(),
        }

def run_anomaly_detection_batch(df, output_dir="reports"):
    """Run anomaly detection across all areas and save JSON report."""
    os.makedirs(output_dir, exist_ok=True)
    detector = AnomalyDetector()
    results  = []

    print(f"\nRunning anomaly detection for {df['area'].nunique()} areas...\n")

    for area in sorted(df["area"].unique()):
        area_df = df[df["area"] == area].sort_values("date").copy()
        area_df = area_df.set_index("date")
        series  = area_df["value"]

        result  = detector.detect(series, area=area)
        results.append(result)

        marker = f"[{result['data_quality']}]"
        na     = result["n_anomalies"]
        print(f"  {area}: {marker} — {na} anomalies — {result['recommended_action'][:50]}...")

    out_path = os.path.join(output_dir, "anomaly_report.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    poor = [r for r in results if r["data_quality"] in ("Poor","Moderate")]
    print(f"\nAnomaly detection complete.")
    print(f"  Areas with data concerns: {len(poor)} / {len(results)}")
    print(f"  Report saved to: {out_path}")
    return results


if __name__ == "__main__":
    from src.data_loader import load_monthly_data
    from src.preprocessing import preprocess_data

    df = load_monthly_data("data/processed/monthly_data.csv")
    df = preprocess_data(df)
    run_anomaly_detection_batch(df)
