"""
Data preparation module: loading, cleaning, validating, and feature-engineering
the retail sales dataset for PVM analysis and forecasting.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── Loading ───────────────────────────────────────────────────────────────────

def load_data(path: str | Path) -> pd.DataFrame:
    """Load CSV sales data and parse dates."""
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"Loaded {len(df):,} rows from {path}")
    return df


# ── Validation ────────────────────────────────────────────────────────────────

REQUIRED_COLS = [
    "date", "year", "month", "sku", "product_group", "market_segment",
    "region", "channel", "unit_price", "volume",
    "gross_revenue", "discount", "net_revenue", "cogs", "gross_profit",
]

NUMERIC_COLS = ["unit_price", "volume", "gross_revenue", "discount",
                "net_revenue", "cogs", "gross_profit"]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Drop rows with null date or SKU
    before = len(df)
    df = df.dropna(subset=["date", "sku"])
    if len(df) < before:
        print(f"Dropped {before - len(df)} rows with null date/SKU.")

    # Coerce numeric columns
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows with non-positive price or volume
    mask = (df["unit_price"] > 0) & (df["volume"] > 0)
    n_bad = (~mask).sum()
    if n_bad:
        print(f"Removed {n_bad} rows with non-positive price/volume.")
    df = df[mask].copy()

    return df


# ── Missing value handling ────────────────────────────────────────────────────

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill remaining NaNs in numeric cols with median per SKU."""
    for col in NUMERIC_COLS:
        if df[col].isna().any():
            df[col] = df.groupby("sku")[col].transform(
                lambda s: s.fillna(s.median())
            )
    return df


# ── Outlier treatment ─────────────────────────────────────────────────────────

def cap_outliers(df: pd.DataFrame, cols: list[str] | None = None,
                 z_threshold: float = 4.0) -> pd.DataFrame:
    """Winsorise extreme values (|z| > threshold) within each SKU."""
    cols = cols or ["unit_price", "volume", "net_revenue"]
    for col in cols:
        grp = df.groupby("sku")[col]
        mean, std = grp.transform("mean"), grp.transform("std")
        z = (df[col] - mean) / std.replace(0, np.nan)
        lower = mean - z_threshold * std
        upper = mean + z_threshold * std
        capped = df[col].clip(lower=lower, upper=upper)
        n_capped = (capped != df[col]).sum()
        if n_capped:
            print(f"Capped {n_capped} outliers in '{col}'.")
        df[col] = capped
    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"]        = df["date"].dt.year
    df["month"]       = df["date"].dt.month
    df["quarter"]     = df["date"].dt.quarter
    df["quarter_str"] = "Q" + df["quarter"].astype(str)
    df["year_month"]  = df["date"].dt.to_period("M").astype(str)
    df["month_sin"]   = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]   = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_lag_features(df: pd.DataFrame,
                     group_keys: list[str],
                     target: str = "net_revenue",
                     lags: list[int] | None = None) -> pd.DataFrame:
    """Add lagged and rolling features for time-series modelling."""
    lags = lags or [1, 3, 6, 12]
    df = df.sort_values(group_keys + ["date"]).copy()
    grp = df.groupby(group_keys)[target]

    for lag in lags:
        df[f"{target}_lag{lag}"] = grp.shift(lag)

    # Rolling stats (12-month window)
    df[f"{target}_roll12_mean"] = grp.shift(1).transform(
        lambda s: s.rolling(12, min_periods=3).mean()
    )
    df[f"{target}_roll12_std"] = grp.shift(1).transform(
        lambda s: s.rolling(12, min_periods=3).std()
    )
    return df


def add_yoy_features(df: pd.DataFrame,
                     group_keys: list[str],
                     metrics: list[str] | None = None) -> pd.DataFrame:
    """Add year-over-year growth rates."""
    metrics = metrics or ["net_revenue", "volume", "unit_price"]
    df = df.sort_values(group_keys + ["date"]).copy()

    for metric in metrics:
        prev = df.groupby(group_keys)[metric].shift(12)
        df[f"{metric}_yoy_growth"] = (df[metric] - prev) / prev.replace(0, np.nan)

    return df


# ── Master pipeline ───────────────────────────────────────────────────────────

def prepare(path: str | Path,
            group_keys: list[str] | None = None) -> pd.DataFrame:
    """Full preparation pipeline. Returns a clean, feature-rich DataFrame."""
    group_keys = group_keys or ["sku", "market_segment", "region", "channel"]

    df = load_data(path)
    df = validate(df)
    df = handle_missing(df)
    df = cap_outliers(df)
    df = add_time_features(df)
    df = add_lag_features(df, group_keys)
    df = add_yoy_features(df, group_keys)

    print(f"Preparation complete. Shape: {df.shape}")
    return df


if __name__ == "__main__":
    path = "/Users/kajalpatel/Projects/retail-pvm-forecast/data/sales_data.csv"
    df = prepare(path)
    print(df.dtypes)
    print(df.describe())
