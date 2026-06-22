import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.data_loader       import load_monthly_data
from src.preprocessing     import preprocess_data
from src.sarima_model      import SarimaTrainer
from src.hybrid_model      import HybridForecaster
from src.metrics           import rmse, mape, r2
from src.health_classifier import classify_area_health


def nrmse(rmse_val: float, y_true: np.ndarray) -> float:
    mean_val = np.mean(np.abs(y_true))
    return (rmse_val / mean_val * 100) if mean_val != 0 else 0.0


def _is_sane(forecast: np.ndarray, y_true: np.ndarray) -> bool:
    if not np.all(np.isfinite(forecast)):
        return False
    max_actual = np.max(np.abs(y_true)) if len(y_true) else 1.0
    return np.max(np.abs(forecast)) <= 5 * max_actual


def evaluate_area(area, area_df, sarima, hybrid, residuals, horizon=12):
    values = area_df["value"].values.astype(float)
    y_test = values[-horizon:]
    sarima_fc = sarima.forecast(horizon).values.astype(float)
    if not _is_sane(sarima_fc, y_test):
        return None, None   

    sarima_m = {
        "rmse" : round(float(rmse(y_test, sarima_fc)), 2),
        "mape" : round(float(mape(y_test, sarima_fc)), 2),
        "r2"   : round(float(r2(y_test,   sarima_fc)), 3),
        "nrmse": round(float(nrmse(rmse(y_test, sarima_fc), y_test)), 2),
    }
    hybrid_fc = hybrid.forecast(sarima, area, residuals, horizon=horizon)
    hybrid_fc = np.array(hybrid_fc, dtype=float)

    model_used = "hybrid"
    if not _is_sane(hybrid_fc, y_test):
        hybrid_fc  = sarima_fc
        model_used = "sarima (fallback)"

    hybrid_m = {
        "rmse" : round(float(rmse(y_test, hybrid_fc)), 2),
        "mape" : round(float(mape(y_test, hybrid_fc)), 2),
        "r2"   : round(float(r2(y_test,   hybrid_fc)), 3),
        "nrmse": round(float(nrmse(rmse(y_test, hybrid_fc), y_test)), 2),
    }

    return sarima_m, hybrid_m, model_used


def select_model(sarima_m, hybrid_m, mape_threshold=0.5):

    improvement = sarima_m["mape"] - hybrid_m["mape"]

    if improvement >= mape_threshold:
        return "hybrid", f"Hybrid reduces MAPE by {improvement:.2f}pp", improvement
    else:
        return "sarima", f"No significant improvement ({improvement:+.2f}pp)", improvement


def main():
    os.makedirs("reports", exist_ok=True)

    df      = load_monthly_data("data/processed/monthly_data.csv")
    df      = preprocess_data(df)
    areas   = sorted(df["area"].unique())
    horizon = 12

    sarima_trainer = SarimaTrainer()
    hybrid         = HybridForecaster()

    rows = []
    print(f"\nRunning auto model selection for {len(areas)} areas...\n")
    print(f"{'Area':<22} {'SARIMA MAPE':>12} {'Hybrid MAPE':>12} {'Improvement':>12} {'Selected':>10} {'Health'}")
    print("-" * 80)

    for area in areas:
        area_df = df[df["area"] == area].sort_values("date").copy()
        values  = area_df["value"].values.astype(float)

        if len(values) < horizon * 2:
            print(f"  {area:<20} Skipped — not enough data")
            continue

        try:
            sarima    = sarima_trainer.load_model(area)
            residuals = pd.read_csv(
                f"models/sarima/{area}_residuals.csv",
                index_col=0
            ).squeeze()

            result = evaluate_area(area, area_df, sarima, hybrid, residuals, horizon)

            # evaluate_area returns 3 values on success, or (None, None) on failure
            if len(result) == 2 or result[0] is None:
                print(f"  {area:<20} Skipped — invalid SARIMA forecast")
                continue

            sarima_m, hybrid_m, model_used_for_hybrid = result

            selected, reason, improvement = select_model(sarima_m, hybrid_m)

            final_m = hybrid_m if selected == "hybrid" else sarima_m
            health  = classify_area_health(final_m["mape"], final_m["r2"])

            print(
                f"  {area:<20} {sarima_m['mape']:>11.2f}% {hybrid_m['mape']:>11.2f}%"
                f" {improvement:>+11.2f}pp {selected:>10}   {health}"
            )

            rows.append({
                "area"             : area,
                "sarima_mape"      : sarima_m["mape"],
                "sarima_rmse"      : sarima_m["rmse"],
                "sarima_nrmse"     : sarima_m["nrmse"],
                "sarima_r2"        : sarima_m["r2"],
                "hybrid_mape"      : hybrid_m["mape"],
                "hybrid_rmse"      : hybrid_m["rmse"],
                "hybrid_nrmse"     : hybrid_m["nrmse"],
                "hybrid_r2"        : hybrid_m["r2"],
                "hybrid_model_used": model_used_for_hybrid,
                "mape_improvement" : round(improvement, 2),
                "selected_model"   : selected,
                "reason"           : reason,
                "health_status"    : health,
            })

        except Exception as e:
            print(f"  {area:<20} Error — {e}")

    print("-" * 80)

    if not rows:
        print("\nNo results generated.")
        return

    report_df = pd.DataFrame(rows).sort_values("hybrid_mape")
    path      = "reports/auto_model_selection_report.csv"
    report_df.to_csv(path, index=False)
    hybrid_wins = report_df[report_df["selected_model"] == "hybrid"]
    good        = report_df[report_df["health_status"].isin(["Excellent", "Good"])]
    print(f"\nSummary:")
    print(f"  Areas evaluated  : {len(rows)}")
    print(f"  Hybrid selected  : {len(hybrid_wins)} / {len(rows)}")
    print(f"  Good/Excellent   : {len(good)} / {len(rows)}")
    print(f"  Median MAPE      : {report_df['hybrid_mape'].median():.2f}%  (hybrid)")
    print(f"  Report saved     : {path}\n")


if __name__ == "__main__":
    main()
