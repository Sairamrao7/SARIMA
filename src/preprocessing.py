import pandas as pd
import numpy as np


def remove_outliers_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return series.clip(lower, upper)


def interpolate_missing(df):
    df["value"] = df["value"].interpolate(method="linear")
    return df


def preprocess_data(df):
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df["value"] = df["value"].interpolate()
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    return df
