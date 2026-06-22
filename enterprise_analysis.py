import os
import json
import pickle
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

from src.data_loader       import load_monthly_data
from src.preprocessing     import preprocess_data
from src.sarima_model      import SarimaTrainer
from src.hybrid_model      import HybridForecaster
from src.drift_detector    import DriftDetector
from src.anomaly_detector  import AnomalyDetector
from src.scenario_engine   import ScenarioEngine
from src.explainability    import ForecastExplainer
from src.horizon_tracker   import HorizonTracker


def main():
    os.makedirs("reports", exist_ok=True)

    print("=" * 60)
    print("  TelanganaForecast — Enterprise Analysis Suite")
    print("=" * 60)

    df             = load_monthly_data("data/processed/monthly_data.csv")
    df             = preprocess_data(df)
    areas          = sorted(df["area"].unique())
    sarima_trainer = SarimaTrainer()
    hybrid_fc      = HybridForecaster()

    drift_det   = DriftDetector()
    anomaly_det = AnomalyDetector()
    scenario_eng= ScenarioEngine()
    explainer   = ForecastExplainer()
    horiz_track = HorizonTracker()

    drift_results       = []
    anomaly_results     = []
    scenario_results    = []
    explainability_res  = []
    horizon_results     = []
    summary_rows        = []

    print(f"\nAnalysing {len(areas)} areas...\n")

    for area in areas:
        print(f"→ {area}")
        area_df  = df[df["area"] == area].sort_values("date").copy()
        actuals  = area_df["value"].values.astype(float)

        sarima_path = f"models/sarima/{area}.pkl"
        resid_path  = f"models/sarima/{area}_residuals.csv"

        if not os.path.exists(sarima_path):
            print(f"  Skipped — no SARIMA model\n")
            continue

        with open(sarima_path, "rb") as f:
            sarima = pickle.load(f)

        residuals = pd.read_csv(resid_path, index_col=0).squeeze()

        try:
            forecast = hybrid_fc.forecast(sarima, area, residuals, horizon=12)
            forecast = np.array(forecast, dtype=float)
        except Exception as e:
            print(f"  Forecast error: {e}\n")
            continue

        sarima_base = sarima.forecast(12).values
        lstm_corr   = forecast - sarima_base

        try:
            fitted = sarima.fittedvalues.values.astype(float)
            min_len = min(len(actuals), len(fitted))
            drift = drift_det.detect(area, actuals[-min_len:], fitted[-min_len:])
            drift_results.append(drift)
            dmark = f"[DRIFT:{drift['severity'].upper()}]" if drift["drift_detected"] else "[stable]"
            print(f"  Drift: {dmark}")
        except Exception as e:
            drift = {"area": area, "drift_detected": False, "severity": "none",
                     "recommendation": str(e), "windows": []}
            drift_results.append(drift)
        try:
            area_s = area_df.set_index("date")["value"]
            anomaly = anomaly_det.detect(area_s, area=area)
            anomaly_results.append(anomaly)
            print(f"  Anomalies: {anomaly['n_anomalies']} found [{anomaly['data_quality']}]")
        except Exception as e:
            anomaly = {"area": area, "n_anomalies": 0, "data_quality": "Unknown",
                       "anomalies": [], "recommended_action": str(e)}
            anomaly_results.append(anomaly)

        try:
            error_std = float(np.std(residuals) * 0.1 + 1e-6)
            scenarios = scenario_eng.run(
                baseline_forecast = forecast,
                error_std         = error_std,
                area              = area,
                scenarios         = ["industrial_growth","festival_demand",
                                     "efficiency_reduction","climate_stress"],
            )
            scenario_results.append({"area": area, "scenarios": scenarios})
            print(f"  Scenarios: {scenarios['n_scenarios']} simulated")
        except Exception as e:
            scenario_results.append({"area": area, "scenarios": {}, "error": str(e)})

        try:
            expl = explainer.explain(
                area            = area,
                actuals         = actuals,
                sarima_forecast = sarima_base,
                lstm_correction = lstm_corr,
            )
            explainability_res.append(expl)
            print(f"  Explainability: {expl['dominant_driver'][0]} dominant, "
                  f"LSTM share={expl['lstm_share_pct']}%")
        except Exception as e:
            explainability_res.append({"area": area, "narrative": str(e),
                                        "lstm_share_pct": 0, "feature_importance": []})

        try:
            def fc_fn(h, _area=area, _sarima=sarima, _resid=residuals):
                return hybrid_fc.forecast(_sarima, _area, _resid, horizon=h)

            horiz = horiz_track.track(
                area        = area,
                actuals     = actuals,
                forecast_fn = fc_fn,
                horizons    = [1, 3, 6, 12],
            )
            horizon_results.append(horiz)
            print(f"  Horizon: reliable up to {horiz['reliable_horizon']} months, "
                  f"decay={horiz['accuracy_decay']}")
        except Exception as e:
            horizon_results.append({"area": area, "horizon_mape": {},
                                     "reliable_horizon": None, "accuracy_decay": "unknown"})

        h_mape = horizon_results[-1].get("horizon_mape", {})
        summary_rows.append({
            "area":                  area,
            "drift_detected":        drift_results[-1].get("drift_detected", False),
            "drift_severity":        drift_results[-1].get("severity", "none"),
            "n_anomalies":           anomaly_results[-1].get("n_anomalies", 0),
            "data_quality":          anomaly_results[-1].get("data_quality", "—"),
            "lstm_share_pct":        explainability_res[-1].get("lstm_share_pct", 0),
            "dominant_driver":       (explainability_res[-1].get("dominant_driver", ["—"])[0]
                                       if explainability_res[-1].get("dominant_driver") else "—"),
            "mape_1mo":              h_mape.get("1"),
            "mape_3mo":              h_mape.get("3"),
            "mape_6mo":              h_mape.get("6"),
            "mape_12mo":             h_mape.get("12"),
            "reliable_horizon_mo":   horizon_results[-1].get("reliable_horizon"),
            "accuracy_decay":        horizon_results[-1].get("accuracy_decay", "—"),
        })

        print()

    _save_json(drift_results,      "reports/drift_report.json")
    _save_json(anomaly_results,    "reports/anomaly_report.json")
    _save_json(scenario_results,   "reports/scenario_report.json")
    _save_json(explainability_res, "reports/explainability_report.json")
    _save_json(horizon_results,    "reports/horizon_report.json")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("reports/enterprise_summary.csv", index=False)

    print("=" * 60)
    print("  Enterprise Analysis Complete")
    print("=" * 60)
    n_drift   = sum(1 for r in drift_results   if r.get("drift_detected"))
    n_anomaly = sum(1 for r in anomaly_results if r.get("n_anomalies", 0) > 0)
    print(f"\n  Areas with drift:     {n_drift} / {len(areas)}")
    print(f"  Areas with anomalies: {n_anomaly} / {len(areas)}")
    print(f"  Reports saved in:     reports/")
    print(f"\n  Files generated:")
    for fname in ["drift_report.json","anomaly_report.json","scenario_report.json",
                  "explainability_report.json","horizon_report.json","enterprise_summary.csv"]:
        size = os.path.getsize(f"reports/{fname}") // 1024
        print(f"    reports/{fname} ({size} KB)")
    print()


def _save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


if __name__ == "__main__":
    main()
