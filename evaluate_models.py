import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.data_loader       import load_monthly_data
from src.preprocessing     import preprocess_data
from src.sarima_model      import SarimaTrainer
from src.lstm_model        import LSTMResidualTrainer
from src.hybrid_model      import HybridForecaster
from src.metrics           import rmse, mape, r2
from src.confidence        import confidence_intervals
from src.health_classifier import classify_area_health


AREA    = "Siddipet"
HORIZON = 12
CI_LEVEL = 0.95   
def main():
    df = load_monthly_data("data/processed/monthly_data.csv")
    df = preprocess_data(df)

    area_df = df[df["area"] == AREA].sort_values("date").copy()
    if area_df.empty:
        raise ValueError(f"No data found for area: {AREA}")

    values    = area_df["value"].values.astype(float)
    last_date = area_df["date"].iloc[-1]

    future_dates = pd.date_range(
        start  = last_date + pd.offsets.MonthBegin(1),
        periods= HORIZON,
        freq   = "MS",
    )

    sarima_trainer = SarimaTrainer()
    sarima         = sarima_trainer.load_model(AREA)

    lstm_trainer          = LSTMResidualTrainer()
    lstm_model, scaler, residual_mean = lstm_trainer.load(AREA)
    residuals = pd.read_csv(
        f"models/sarima/{AREA}_residuals.csv",
        index_col=0
    ).squeeze()

    hybrid = HybridForecaster()

    if len(values) >= HORIZON * 2:
        y_test    = values[-HORIZON:]
        y_train   = values[:-HORIZON]
        test_fc   = hybrid.forecast(sarima, AREA, residuals, horizon=HORIZON)
        test_fc   = np.array(test_fc, dtype=float)

        if np.all(np.isfinite(test_fc)) and np.max(np.abs(test_fc)) < 5 * np.max(np.abs(y_test)):
            held_rmse = rmse(y_test, test_fc)
            held_mape = mape(y_test, test_fc)
            held_r2   = r2(y_test, test_fc)
            error_std = float(np.std(y_test - test_fc))
            health    = classify_area_health(held_mape, held_r2)
        else:

            test_fc   = sarima.forecast(HORIZON).values.astype(float)
            held_rmse = rmse(y_test, test_fc)
            held_mape = mape(y_test, test_fc)
            held_r2   = r2(y_test, test_fc)
            error_std = float(np.std(y_test - test_fc))
            health    = classify_area_health(held_mape, held_r2)
            print(f"  [!] Hybrid overflow detected — using SARIMA-only evaluation.")
    else:
        error_std = float(np.std(residuals)) * 0.5
        held_rmse = held_mape = held_r2 = float("nan")
        health    = "Insufficient data"

    forecast = hybrid.forecast(sarima, AREA, residuals, horizon=HORIZON)
    forecast = np.array(forecast, dtype=float)

    if not np.all(np.isfinite(forecast)):
        print("  [!] Hybrid forecast invalid — falling back to SARIMA.")
        forecast = sarima.forecast(HORIZON).values.astype(float)

    lower, upper = confidence_intervals(forecast, error_std, level=CI_LEVEL)

    ci_label = "95%" if CI_LEVEL == 0.95 else "68%"

    print()
    print("=" * 70)
    print(f"  HYBRID SARIMA+LSTM FORECAST  —  {AREA}")
    print("=" * 70)
    print(f"  Horizon    : {HORIZON} months")
    print(f"  From       : {future_dates[0].strftime('%b %Y')}")
    print(f"  To         : {future_dates[-1].strftime('%b %Y')}")
    print(f"  Confidence : {ci_label}")
    print()

    if not np.isnan(held_mape):
        print(f"  Back-test evaluation (last {HORIZON} months):")
        print(f"    RMSE   = {held_rmse:.2f}")
        print(f"    MAPE   = {held_mape:.2f}%")
        print(f"    R\u00B2     = {held_r2:.3f}")
        print(f"    Health = {health}")
    print()

    result_df = pd.DataFrame({
        "Month"         : future_dates.strftime("%b-%Y"),
        "Forecast (MW)" : np.round(forecast, 2),
        f"Lower {ci_label}": np.round(lower,    2),
        f"Upper {ci_label}": np.round(upper,    2),
    })

    print(result_df.to_string(index=False))
    print("=" * 70)
    print()

    print(f"  Summary:")
    print(f"    Mean forecast : {np.mean(forecast):.1f} MW")
    print(f"    Peak forecast : {np.max(forecast):.1f} MW  ({future_dates[np.argmax(forecast)].strftime('%b %Y')})")
    print(f"    Trough        : {np.min(forecast):.1f} MW  ({future_dates[np.argmin(forecast)].strftime('%b %Y')})")
    print(f"    Mean CI width : ±{np.mean(upper - forecast):.1f} MW")
    print()


if __name__ == "__main__":
    main()
