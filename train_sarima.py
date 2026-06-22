import os
import json
import pandas as pd
from src.data_loader import load_monthly_data
from src.preprocessing import preprocess_data
from src.sarima_model import SarimaTrainer


def load_drift_areas(path="reports/drift_report.json"):

    if not os.path.exists(path):
        return set()
    try:
        with open(path) as f:
            report = json.load(f)
        return {
            r["area"]
            for r in report
            if r.get("drift_detected") and r.get("severity") in ("critical", "high")
        }
    except Exception:
        return set()


def main():
    df      = load_monthly_data("data/processed/monthly_data.csv")
    df      = preprocess_data(df)
    trainer = SarimaTrainer()
    areas   = df["area"].unique()


    drift_areas = load_drift_areas()
    if drift_areas:
        print(f"\nDrift-flagged areas (extended search): {sorted(drift_areas)}")

    print(f"\nTraining SARIMA for {len(areas)} areas...\n")

    for area in areas:
        is_drift = area in drift_areas
        flag = " [DRIFT — extended configs]" if is_drift else ""
        print(f"→ Training SARIMA for: {area}{flag}")
        try:
            trainer.train_area(df, area, is_drift_area=is_drift)
            print("  Done\n")
        except Exception as e:
            print(f"  Error: {e}\n")


if __name__ == "__main__":
    main()
