import pickle
import os
import numpy as np
from sklearn.preprocessing import StandardScaler


class TargetNormalizer:

    def fit_transform(self, series, area):
        os.makedirs("scalers", exist_ok=True)
        scaler = StandardScaler()
        values = np.array(series).reshape(-1, 1)
        scaled = scaler.fit_transform(values)
        with open(f"scalers/{area}_target.pkl", "wb") as f:
            pickle.dump(scaler, f)
        return scaled.flatten()

    def inverse(self, values, area):
        path = f"scalers/{area}_target.pkl"
        if not os.path.exists(path):
            return np.array(values)
        scaler = pickle.load(open(path, "rb"))
        return scaler.inverse_transform(
            np.array(values).reshape(-1, 1)
        ).flatten()
