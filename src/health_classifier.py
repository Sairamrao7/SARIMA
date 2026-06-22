def classify_area_health(mape: float, r2: float) -> str:

    if mape is None:
        return "Needs Review"

    if mape <= 5:
        return "Excellent"
    if mape <= 12:
        return "Good"
    if mape <= 25:
        return "Moderate"
    return "Needs Review"
