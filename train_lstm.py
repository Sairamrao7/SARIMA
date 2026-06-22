import os
import pandas as pd
from src.lstm_model import LSTMResidualTrainer


def main():
    trainer      = LSTMResidualTrainer()
    residual_dir = "models/sarima"

    files = sorted(f for f in os.listdir(residual_dir) if f.endswith("_residuals.csv"))
    print(f"\nTraining LSTM for {len(files)} areas...\n")

    for file in files:
        area = file.replace("_residuals.csv", "")
        path = os.path.join(residual_dir, file)

        print(f"→ Training LSTM for: {area}")
        try:
            residuals = pd.read_csv(path, index_col=0)
            residual_series = (
                residuals["value"] if "value" in residuals.columns
                else residuals.squeeze()
            )
            trainer.train(residual_series, area)
            print("  Done\n")
        except Exception as e:
            print(f"  Error: {e}\n")


if __name__ == "__main__":
    main()
