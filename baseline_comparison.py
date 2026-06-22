import pandas as pd

from src.data_loader import load_monthly_data
from src.sarima_model import SarimaTrainer
from src.hybrid_model import HybridForecaster
from src.backtesting import rolling_backtest


def main():
    data_path = "data/processed/monthly_data.csv"
    horizon = 12
    report_path = "reports/baseline_comparison.csv"

    df = load_monthly_data(data_path)
    areas = sorted(df["area"].unique())

    sarima_trainer = SarimaTrainer()
    hybrid = HybridForecaster()

    rows = []
    print(f"Running baseline comparison for {len(areas)} areas...\n")

    for area in areas:
        area_df = df[df["area"] == area].sort_values("date")
        values = area_df["value"].values

        if len(values) < horizon * 2:
            print(f"Skipped {area} (not enough data)")
            continue

        try:
            sarima = sarima_trainer.load_model(area)
            residuals = pd.read_csv(
                f"models/sarima/{area}_residuals.csv",
                index_col=0
            ).squeeze()

            sarima_metrics = rolling_backtest(
                y_true=values,
                forecast_fn=lambda h: sarima.forecast(h).values,
                horizon=horizon
            )

            hybrid_metrics = rolling_backtest(
                y_true=values,
                forecast_fn=lambda h: hybrid.forecast(sarima, area, residuals, h),
                horizon=horizon
            )

            sarima_mape = sarima_metrics["mape_mean"]
            hybrid_mape = hybrid_metrics["mape_mean"]
            improvement = (
                (sarima_mape - hybrid_mape) / sarima_mape * 100
                if sarima_mape != 0 else 0
            )

            rows.append({
                "area": area,
                "sarima_rmse": round(sarima_metrics["rmse_mean"], 2),
                "sarima_mape": round(sarima_mape, 2),
                "sarima_r2": round(sarima_metrics["r2_mean"], 3),
                "hybrid_rmse": round(hybrid_metrics["rmse_mean"], 2),
                "hybrid_mape": round(hybrid_mape, 2),
                "hybrid_r2": round(hybrid_metrics["r2_mean"], 3),
                "mape_improvement_percent": round(improvement, 2),
            })

            print(
                f"{area}: SARIMA MAPE={sarima_mape:.2f}% | "
                f"Hybrid MAPE={hybrid_mape:.2f}% | "
                f"Improvement={improvement:.2f}%"
            )

        except FileNotFoundError:
            print(f"Skipped {area} (missing model)")

    report_df = pd.DataFrame(rows).sort_values("mape_improvement_percent", ascending=False)
    report_df.to_csv(report_path, index=False)

    print("\nBaseline comparison completed.")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
