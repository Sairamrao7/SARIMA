import os
import pickle
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


class LSTMResidualTrainer:

    window = 12

    def create_sequences(self, data):
        X, y = [], []
        for i in range(len(data) - self.window):
            X.append(data[i: i + self.window])
            y.append(data[i + self.window])
        return np.array(X), np.array(y)

    def train(self, residuals, area, n_units=32):
        os.makedirs("models/lstm", exist_ok=True)
        os.makedirs("scalers",     exist_ok=True)

        residuals = np.array(residuals, dtype=float)
        residuals = np.clip(residu
        residual_mean = float(np.mean(residuals))
        centered      = residuals - residual_mean

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = scaler.fit_transform(centered.reshape(-1, 1))

        X, y = self.create_sequences(scaled)
        if len(X) == 0:
            raise ValueError(f"Not enough data for {area} — need ≥{self.window+1} points")

        X = X.reshape((X.shape[0], X.shape[1], 1))

        model = Sequential([
            LSTM(n_units, input_shape=(self.window, 1)),
            Dropout(0.1),
            Dense(1),
        ])
        model.compile(loss="mse", optimizer="adam")

        val_split = 0.1 if len(X) >= 20 else 0.0
        callbacks = []
        if val_split > 0:
            callbacks.append(EarlyStopping(
                monitor="val_loss", patience=15,
                restore_best_weights=True, verbose=0
            ))

        model.fit(
            X, y,
            epochs=150,
            batch_size=8,
            validation_split=val_split,
            callbacks=callbacks,
            verbose=0,
            shuffle=False,
        )

        model.save(f"models/lstm/{area}.h5")
        with open(f"scalers/{area}_scaler.pkl", "wb") as f:
            pickle.dump((scaler, residual_mean), f)

    def load(self, area):
        model   = load_model(f"models/lstm/{area}.h5", compile=False)
        payload = pickle.load(open(f"scalers/{area}_scaler.pkl", "rb"))
        if isinstance(payload, tuple):
            scaler, mean = payload
        else:
            scaler, mean = payload, 0.0
        return model, scaler, mean
