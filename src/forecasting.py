"""
Forecasting module: feature preparation, model training, evaluation,
and forward-looking revenue/volume predictions.

Models available
----------------
  linear      – Ridge Regression (fast baseline)
  random_forest – Random Forest Regressor
  gradient_boost – Gradient Boosting Regressor
  all         – train all three and return the best by RMSE
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Literal

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import joblib

warnings.filterwarnings("ignore")


# ── Feature columns used by all models ───────────────────────────────────────

CATEGORICAL_COLS = ["sku", "product_group", "market_segment", "region", "channel"]
NUMERIC_FEATURES = [
    "year", "month", "quarter",
    "month_sin", "month_cos",
    "net_revenue_lag1",  "net_revenue_lag3",
    "net_revenue_lag6",  "net_revenue_lag12",
    "net_revenue_roll12_mean", "net_revenue_roll12_std",
    "net_revenue_yoy_growth",
    "volume_yoy_growth", "unit_price_yoy_growth",
]
TARGET = "net_revenue"


# ── Encoder registry ──────────────────────────────────────────────────────────

class CategoricalEncoder:
    """Fit label-encoders on training data; transform both train & test."""

    def __init__(self):
        self.encoders: dict[str, LabelEncoder] = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, le in self.encoders.items():
            if col in df.columns:
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in known else le.classes_[0]
                )
                df[col] = le.transform(df[col])
        return df


# ── Dataset prep ──────────────────────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame,
                         encoder: CategoricalEncoder | None = None,
                         fit_encoder: bool = True
                         ) -> tuple[pd.DataFrame, pd.Series, CategoricalEncoder]:
    """
    Build X, y ready for sklearn models.

    Returns
    -------
    X, y, encoder
    """
    df = df.copy()

    if fit_encoder:
        encoder = CategoricalEncoder()
        df = encoder.fit_transform(df)
    else:
        df = encoder.transform(df)

    feature_cols = (
        [c for c in CATEGORICAL_COLS if c in df.columns]
        + [c for c in NUMERIC_FEATURES if c in df.columns]
    )

    X = df[feature_cols].copy()
    y = df[TARGET].copy()

    # Drop rows where target or any lag is NaN
    valid = y.notna() & X.notna().all(axis=1)
    X, y = X[valid], y[valid]

    return X, y, encoder


def train_test_split_temporal(df: pd.DataFrame,
                              test_years: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train/test by time (last N years = test)."""
    cutoff = df["year"].max() - test_years + 1
    train = df[df["year"] < cutoff].copy()
    test  = df[df["year"] >= cutoff].copy()
    print(f"Train: {train['year'].min()}–{train['year'].max()}  "
          f"({len(train):,} rows)")
    print(f"Test : {test['year'].min()}–{test['year'].max()}  "
          f"({len(test):,} rows)")
    return train, test


# ── Model definitions ─────────────────────────────────────────────────────────

def _build_models() -> dict[str, object]:
    return {
        "linear": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=1.0)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=12,
            min_samples_leaf=5, n_jobs=-1, random_state=42,
        ),
        "gradient_boost": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=5, subsample=0.8, random_state=42,
        ),
    }


# ── Training & evaluation ─────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100
    metrics = dict(label=label, MAE=round(mae, 2), RMSE=round(rmse, 2),
                   R2=round(r2, 4), MAPE_pct=round(mape, 2))
    print(f"  {label:20s}  MAE={mae:,.0f}  RMSE={rmse:,.0f}  "
          f"R²={r2:.4f}  MAPE={mape:.2f}%")
    return metrics


def train_models(df: pd.DataFrame,
                 model_type: Literal["linear", "random_forest",
                                     "gradient_boost", "all"] = "all",
                 test_years: int = 2,
                 cv_folds: int = 3,
                 save_dir: str | Path | None = None
                 ) -> dict:
    """
    Train and evaluate one or all models.

    Returns
    -------
    dict with keys:
        'best_model', 'best_name', 'encoder',
        'metrics'    (list of metric dicts),
        'test_preds' (DataFrame with actuals & predictions)
    """
    train_df, test_df = train_test_split_temporal(df, test_years)

    X_train, y_train, encoder = build_feature_matrix(train_df, fit_encoder=True)
    X_test,  y_test,  _       = build_feature_matrix(test_df,  encoder=encoder, fit_encoder=False)

    models = _build_models()
    if model_type != "all":
        models = {model_type: models[model_type]}

    print("\n=== Cross-validation (TimeSeriesSplit) ===")
    tscv = TimeSeriesSplit(n_splits=cv_folds)
    cv_results = {}
    for name, mdl in models.items():
        scores = cross_val_score(mdl, X_train, y_train,
                                 cv=tscv, scoring="r2", n_jobs=-1)
        cv_results[name] = scores.mean()
        print(f"  {name:20s}  CV R²={scores.mean():.4f} ± {scores.std():.4f}")

    print("\n=== Fitting on full training set ===")
    fitted = {}
    metrics = []
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        fitted[name] = mdl
        y_pred = mdl.predict(X_test)
        metrics.append(evaluate(y_test.values, y_pred, label=name))

    # Select best by RMSE
    best_name = min(metrics, key=lambda m: m["RMSE"])["label"]
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name}")

    # Build prediction DataFrame
    test_preds = test_df[["date", "year", "month", "sku",
                           "product_group", "market_segment",
                           "region", "channel", "net_revenue"]].copy()
    test_preds["predicted_revenue"] = fitted[best_name].predict(X_test)
    test_preds["residual"]          = test_preds["net_revenue"] - test_preds["predicted_revenue"]
    test_preds["pct_error"]         = (test_preds["residual"]
                                       / test_preds["net_revenue"].replace(0, np.nan) * 100)

    # Optionally persist model & encoder
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, save_dir / f"{best_name}_model.pkl")
        joblib.dump(encoder,    save_dir / "encoder.pkl")
        print(f"Saved model & encoder to {save_dir}")

    return {
        "best_model":  best_model,
        "best_name":   best_name,
        "all_models":  fitted,
        "encoder":     encoder,
        "metrics":     pd.DataFrame(metrics),
        "test_preds":  test_preds,
    }


# ── Feature importance ────────────────────────────────────────────────────────

def feature_importance(model, X: pd.DataFrame) -> pd.DataFrame:
    """Extract feature importances (tree models) or coefficients (linear)."""
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "named_steps"):
        inner = model.named_steps["model"]
        imp = np.abs(inner.coef_)
    else:
        return pd.DataFrame()

    return (pd.DataFrame({"feature": X.columns, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True))


# ── Forward forecast ──────────────────────────────────────────────────────────

def forecast_future(df: pd.DataFrame,
                    model,
                    encoder: CategoricalEncoder,
                    n_months: int = 12) -> pd.DataFrame:
    """
    Iteratively forecast the next n_months using the last available data
    as the rolling base (walk-forward simulation).

    Returns a DataFrame with predicted_revenue for each dimension × future month.
    """
    from dateutil.relativedelta import relativedelta

    last_date  = df["date"].max()
    group_keys = ["sku", "product_group", "market_segment", "region", "channel"]

    # Use the most recent 12-month slice as the seed
    seed = df[df["date"] >= last_date - pd.DateOffset(months=11)].copy()
    predictions = []

    for step in range(1, n_months + 1):
        target_date = last_date + pd.DateOffset(months=step)
        target_year  = target_date.year
        target_month = target_date.month

        # Build synthetic rows for each unique dimension combination
        dims = df[group_keys].drop_duplicates().copy()
        dims["date"]    = target_date
        dims["year"]    = target_year
        dims["month"]   = target_month
        dims["quarter"] = (target_month - 1) // 3 + 1
        dims["month_sin"] = np.sin(2 * np.pi * target_month / 12)
        dims["month_cos"] = np.cos(2 * np.pi * target_month / 12)

        # Carry forward lag features from seed
        for lag in [1, 3, 6, 12]:
            ref_date = target_date - pd.DateOffset(months=lag)
            ref = (seed[seed["date"] == ref_date]
                   .set_index(group_keys)["net_revenue"])
            dims[f"net_revenue_lag{lag}"] = dims.set_index(group_keys).index.map(ref)

        for stat in ["roll12_mean", "roll12_std", "yoy_growth"]:
            col = f"net_revenue_{stat}"
            if col in seed.columns:
                ref = seed.groupby(group_keys)[col].last()
                dims[col] = dims.set_index(group_keys).index.map(ref)

        for stat in ["volume_yoy_growth", "unit_price_yoy_growth"]:
            if stat in seed.columns:
                ref = seed.groupby(group_keys)[stat].last()
                dims[stat] = dims.set_index(group_keys).index.map(ref)

        X_future, _, _ = build_feature_matrix(dims, encoder=encoder, fit_encoder=False)
        dims = dims.iloc[X_future.index]  # align after NaN drop
        dims["predicted_revenue"] = model.predict(X_future)
        dims["predicted_revenue"] = dims["predicted_revenue"].clip(lower=0)

        # Add to seed so future lags use predicted values
        dims["net_revenue"] = dims["predicted_revenue"]
        seed = pd.concat([seed, dims[seed.columns.intersection(dims.columns)]],
                         ignore_index=True)

        predictions.append(dims[group_keys + ["date", "year", "month",
                                               "predicted_revenue"]])

    return pd.concat(predictions, ignore_index=True)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/Users/kajalpatel/Projects/retail-pvm-forecast")
    from src.data_preparation import prepare

    df = prepare("/Users/kajalpatel/Projects/retail-pvm-forecast/data/sales_data.csv")
    results = train_models(df, model_type="all", test_years=2,
                           save_dir="/Users/kajalpatel/Projects/retail-pvm-forecast/outputs/models")
    print("\nMetrics:\n", results["metrics"].to_string(index=False))
    print("\nSample predictions:\n", results["test_preds"].head(10).to_string(index=False))
