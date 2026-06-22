import os
import pickle
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from src.data_loader      import load_monthly_data
from src.preprocessing    import preprocess_data
from src.sarima_model     import SarimaTrainer
from src.hybrid_model     import HybridForecaster
from src.metrics          import rmse, mape, r2
from src.health_classifier import classify_area_health


def nrmse(rmse_val, y_true):
    mean_val = np.mean(np.abs(y_true))
    return (rmse_val / mean_val * 100) if mean_val != 0 else 0.0


def _forecast_is_sane(forecast: np.ndarray, y_true: np.ndarray) -> bool:
    """Return False if forecast has overflowed or is wildly off scale."""
    if not np.all(np.isfinite(forecast)):
        return False
    max_actual = np.max(np.abs(y_true)) if len(y_true) else 1.0
    if max_actual > 0 and np.max(np.abs(forecast)) > 5 * max_actual:
        return False
    return True


def main():
    df = load_monthly_data("data/processed/monthly_data.csv")
    df = preprocess_data(df)

    areas          = df["area"].unique()
    sarima_trainer = SarimaTrainer()
    hybrid         = HybridForecaster()

    rows = []
    os.makedirs("reports", exist_ok=True)

    print(f"\nRunning batch backtest for {len(areas)} areas...\n")

    for area in areas:
        print(f"-> Processing area: {area}")
        try:
            area_df = df[df["area"] == area].sort_values("date").copy()
            if len(area_df) < 24:
                print("  Skipped (need at least 24 months)\n")
                continue

            y_true = area_df.tail(12)["value"].values.astype(float)

            sarima_model = sarima_trainer.load_model(area)
            residuals    = pd.read_csv(
                f"models/sarima/{area}_residuals.csv", index_col=0
            ).squeeze()

            forecast = hybrid.forecast(sarima_model, area, residuals, horizon=12)
            forecast = np.array(forecast, dtype=float)

            model_used = "Hybrid"
            if not _forecast_is_sane(forecast, y_true):
                warnings.warn(
                    f"{area}: hybrid forecast failed sanity check — "
                    "falling back to SARIMA-only."
                )
                forecast   = sarima_model.forecast(12).values.astype(float)
                model_used = "SARIMA (fallback)"
                if not _forecast_is_sane(forecast, y_true):
                    print(f"  Skipped — even SARIMA forecast is invalid\n")
                    continue

            rmse_val  = rmse(y_true, forecast)
            mape_val  = mape(y_true, forecast)
            r2_val    = r2(y_true, forecast)
            nrmse_val = nrmse(rmse_val, y_true)
            health    = classify_area_health(mape_val, r2_val)

            print(
                f"  RMSE:{rmse_val:9.2f}  NRMSE:{nrmse_val:5.1f}%  "
                f"MAPE:{mape_val:7.2f}%  R2:{r2_val:7.3f}  [{health}]\n"
            )

            rows.append({
                "area":           area,
                "target":         "load",
                "model":          model_used,
                "horizon_months": 12,
                "rmse":           round(rmse_val,  2),
                "nrmse_pct":      round(nrmse_val, 2),
                "mape":           round(mape_val,  2),
                "r2":             round(r2_val,    3),
                "health_status":  health,
            })

        except Exception as e:
            print(f"  Skipped — {e}\n")

    if not rows:
        print("\nNo results generated.\n")
        return

    report_df = pd.DataFrame(rows).sort_values("mape")
    csv_path  = "reports/batch_metrics_with_r2.csv"
    report_df.to_csv(csv_path, index=False)

    good = report_df[report_df["health_status"].isin(["Excellent", "Good"])]
    print(f"\n{'='*55}")
    print(f"  Areas evaluated : {len(rows)}")
    print(f"  Median MAPE     : {report_df['mape'].median():.2f}%")
    print(f"  Median NRMSE    : {report_df['nrmse_pct'].median():.1f}%")
    print(f"  Good/Excellent  : {len(good)} / {len(rows)}")
    print(f"  Report saved    : {csv_path}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
