"""
HybridForecaster — SARIMA + LSTM residual correction.

All fixes consolidated:
  - Relative fallback threshold (residual_std / sarima_scale > 0.50)
  - Reads (scaler, residual_mean) tuple from updated lstm_model
  - Clips scaled lstm_preds to [0,1] BEFORE inverse_transform to prevent overflow
  - Improved weight schedule for clean areas
"""
import numpy as np
import pickle
from tensorflow.keras.models import load_model


class HybridForecaster:

    def forecast(self, sarima_model, area, residuals, horizon=12):
        residuals = np.array(residuals, dtype=float)
        sarima_forecast = sarima_model.forecast(horizon).values.astype(float)
        residual_std  = float(np.std(residuals))
        residual_mean = float(np.mean(residuals))
        sarima_scale  = float(np.mean(np.abs(sarima_forecast))) or 1.0
        relative_vol  = residual_std / sarima_scale

        if residual_std < 1e-4 or relative_vol > 0.50:
            return sarima_forecast
        try:
            lstm_model = load_model(f"models/lstm/{area}.h5", compile=False)
            payload    = pickle.load(open(f"scalers/{area}_scaler.pkl", "rb"))
            if isinstance(payload, tuple):
                scaler, stored_mean = payload
            else:
                scaler, stored_mean = payload, residual_mean
        except Exception:
            return sarima_forecast
        seed = np.clip(
            residuals[-12:] - stored_mean,
            -3 * residual_std, 3 * residual_std
        )
        seq = scaler.transform(seed.reshape(-1, 1))
        seq = np.clip(seq, 0.0, 1.0)
        lstm_preds = []
        for _ in range(horizon):
            pred = float(lstm_model.predict(seq.reshape(1, 12, 1), verbose=0)[0][0])
            # FIX: clip to [0,1] BEFORE inverse_transform — prevents overflow
            pred = float(np.clip(pred, 0.0, 1.0))
            lstm_preds.append(pred)
            seq = np.vstack([seq[1:], [[pred]]])

        lstm_arr = np.array(lstm_preds).reshape(-1, 1)
        lstm_correction = scaler.inverse_transform(lstm_arr).flatten() + stored_mean

        if np.any(~np.isfinite(lstm_correction)):
            return sarima_forecast

        if   relative_vol < 0.05:  weight = 0.35
        elif relative_vol < 0.15:  weight = 0.20
        elif relative_vol < 0.30:  weight = 0.10
        else:                      weight = 0.04
        hybrid = sarima_forecast + weight * lstm_correction
        lo = sarima_forecast * 0.50
        hi = sarima_forecast * 1.50
        hybrid = np.clip(hybrid, np.minimum(lo, hi), np.maximum(lo, hi))

        if np.any(~np.isfinite(hybrid)):
            return sarima_forecast

        return hybrid
