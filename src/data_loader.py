import pandas as pd
import numpy as np
import warnings


def load_monthly_data(path: str) -> pd.DataFrame:

    df = pd.read_csv(path)

    df.columns = df.columns.str.strip().str.lower()

    if "load" in df.columns and "value" not in df.columns:
        df = df.rename(columns={"load": "value"})

    required = {"date", "area", "value"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    df["date"]  = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])

    cross_median = df.groupby("area")["value"].median()
    overall_p50  = float(cross_median.median())

    for area in df["area"].unique():
        area_median = float(cross_median.get(area, overall_p50))
        if overall_p50 > 0 and area_median > overall_p50 * 100:
            cap = df.loc[df["area"] == area, "value"].quantile(0.99)
            n_capped = (df.loc[df["area"] == area, "value"] > cap).sum()
            if n_capped > 0:
                warnings.warn(
                    f"Area '{area}': {n_capped} values exceed plausibility cap "
                    f"({cap:.1f}). Likely unit mismatch. Capping to 99th pct.",
                    UserWarning, stacklevel=2
                )
                df.loc[df["area"] == area, "value"] = \
                    df.loc[df["area"] == area, "value"].clip(upper=cap)

    return df[["date", "area", "value"]].copy()
