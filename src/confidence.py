import numpy as np


def confidence_intervals(forecast: np.ndarray, error_std: float, level: float = 0.95):

    if level == 0.68:
        z = 1.0
    elif level == 0.95:
        z = 1.96
    else:
        raise ValueError("Supported confidence levels: 0.68, 0.95")

    margin = z * error_std
    lower = np.array(forecast) - margin
    upper = np.array(forecast) + margin
    return lower, upper
