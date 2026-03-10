"""
Price-Volume-Mix (PVM) Analysis module.

Decomposes revenue changes between two periods into three effects:

  Price Effect  = (P_curr - P_prev) × V_prev
  Volume Effect = (V_curr - V_prev) × P_prev
  Mix Effect    = Total ΔRevenue - Price Effect - Volume Effect

The mix effect captures the shift in the composition (product / segment /
channel) of sales independent of pure price or volume movements.

Supports multiple granularities:
  - SKU-level
  - Product-group level
  - Market-segment level
  - Full waterfall (aggregate)
"""

import pandas as pd
import numpy as np
from typing import Literal


# ── Period helpers ────────────────────────────────────────────────────────────

def _period_agg(df: pd.DataFrame,
                group_keys: list[str],
                period_col: str,
                period_value) -> pd.DataFrame:
    """Aggregate a single period's price (avg) and volume (sum)."""
    subset = df[df[period_col] == period_value]
    agg = (
        subset.groupby(group_keys)
        .agg(
            volume    = ("volume",      "sum"),
            net_rev   = ("net_revenue", "sum"),
        )
        .reset_index()
    )
    agg["avg_price"] = agg["net_rev"] / agg["volume"].replace(0, np.nan)
    return agg


# ── Core PVM computation ──────────────────────────────────────────────────────

def compute_pvm(df: pd.DataFrame,
                prev_period,
                curr_period,
                period_col: str = "year",
                group_keys: list[str] | None = None) -> pd.DataFrame:
    """
    Compute PVM decomposition between two periods.

    Parameters
    ----------
    df          : prepared sales DataFrame
    prev_period : value identifying the base period (e.g. 2022)
    curr_period : value identifying the current period (e.g. 2023)
    period_col  : column used to filter periods ('year' or 'year_month')
    group_keys  : dimensions to preserve in the output

    Returns
    -------
    DataFrame with columns:
        group_keys + [price_effect, volume_effect, mix_effect,
                      total_delta_rev, prev_rev, curr_rev, pvm_check]
    """
    group_keys = group_keys or ["sku", "product_group"]

    prev = _period_agg(df, group_keys, period_col, prev_period)
    curr = _period_agg(df, group_keys, period_col, curr_period)

    merged = prev.merge(curr, on=group_keys, suffixes=("_prev", "_curr"), how="outer")
    merged = merged.fillna(0)

    # Price effect: volume held at previous level
    merged["price_effect"] = (
        (merged["avg_price_curr"] - merged["avg_price_prev"]) * merged["volume_prev"]
    )

    # Volume effect: price held at previous level
    merged["volume_effect"] = (
        (merged["volume_curr"] - merged["volume_prev"]) * merged["avg_price_prev"]
    )

    merged["prev_rev"]         = merged["net_rev_prev"]
    merged["curr_rev"]         = merged["net_rev_curr"]
    merged["total_delta_rev"]  = merged["curr_rev"] - merged["prev_rev"]

    # Mix effect = residual
    merged["mix_effect"] = (
        merged["total_delta_rev"]
        - merged["price_effect"]
        - merged["volume_effect"]
    )

    # Sanity check column (should be ~0)
    merged["pvm_check"] = (
        merged["price_effect"]
        + merged["volume_effect"]
        + merged["mix_effect"]
        - merged["total_delta_rev"]
    ).round(6)

    cols = (group_keys
            + ["prev_rev", "curr_rev", "total_delta_rev",
               "price_effect", "volume_effect", "mix_effect", "pvm_check"])
    return merged[cols].sort_values("total_delta_rev", ascending=False).reset_index(drop=True)


# ── Aggregate waterfall ───────────────────────────────────────────────────────

def waterfall_summary(pvm_df: pd.DataFrame) -> pd.Series:
    """Roll up PVM effects to a single aggregate waterfall row."""
    return pd.Series({
        "prev_total_revenue":  pvm_df["prev_rev"].sum(),
        "curr_total_revenue":  pvm_df["curr_rev"].sum(),
        "total_delta_revenue": pvm_df["total_delta_rev"].sum(),
        "price_effect":        pvm_df["price_effect"].sum(),
        "volume_effect":       pvm_df["volume_effect"].sum(),
        "mix_effect":          pvm_df["mix_effect"].sum(),
        "price_effect_pct":    pvm_df["price_effect"].sum() / pvm_df["prev_rev"].sum() * 100,
        "volume_effect_pct":   pvm_df["volume_effect"].sum() / pvm_df["prev_rev"].sum() * 100,
        "mix_effect_pct":      pvm_df["mix_effect"].sum() / pvm_df["prev_rev"].sum() * 100,
        "total_growth_pct":    pvm_df["total_delta_rev"].sum() / pvm_df["prev_rev"].sum() * 100,
    }).round(2)


# ── Multi-period rolling PVM ──────────────────────────────────────────────────

def rolling_annual_pvm(df: pd.DataFrame,
                       group_keys: list[str] | None = None,
                       period_col: str = "year") -> pd.DataFrame:
    """
    Compute PVM for every consecutive pair of years in the dataset.
    Returns a stacked DataFrame with a 'curr_period' column.
    """
    group_keys = group_keys or ["sku", "product_group"]
    years = sorted(df[period_col].unique())
    frames = []

    for prev_yr, curr_yr in zip(years[:-1], years[1:]):
        pvm = compute_pvm(df, prev_yr, curr_yr,
                          period_col=period_col,
                          group_keys=group_keys)
        pvm.insert(0, "curr_period", curr_yr)
        pvm.insert(0, "prev_period", prev_yr)
        frames.append(pvm)

    return pd.concat(frames, ignore_index=True)


# ── Segment-level mix shift analysis ─────────────────────────────────────────

def segment_mix_shift(df: pd.DataFrame,
                      prev_period: int,
                      curr_period: int,
                      period_col: str = "year",
                      segment_col: str = "market_segment") -> pd.DataFrame:
    """
    Quantify how the revenue mix shifted across segments between two periods.
    """
    def _share(period_val):
        sub = df[df[period_col] == period_val]
        rev = sub.groupby(segment_col)["net_revenue"].sum()
        return (rev / rev.sum() * 100).rename(f"share_{period_val}")

    s_prev = _share(prev_period)
    s_curr = _share(curr_period)
    rev_prev = df[df[period_col] == prev_period].groupby(segment_col)["net_revenue"].sum().rename("rev_prev")
    rev_curr = df[df[period_col] == curr_period].groupby(segment_col)["net_revenue"].sum().rename("rev_curr")

    result = pd.concat([rev_prev, rev_curr, s_prev, s_curr], axis=1).fillna(0)
    result["share_shift_pp"] = result[f"share_{curr_period}"] - result[f"share_{prev_period}"]
    result["rev_delta"] = result["rev_curr"] - result["rev_prev"]
    return result.reset_index().sort_values("rev_delta", ascending=False)


# ── Profitability bridging ────────────────────────────────────────────────────

def gross_profit_bridge(df: pd.DataFrame,
                        prev_period: int,
                        curr_period: int,
                        period_col: str = "year",
                        group_keys: list[str] | None = None) -> pd.DataFrame:
    """
    Extend PVM to include a gross-profit bridge:
        GP delta = Revenue delta - COGS delta
    """
    group_keys = group_keys or ["sku", "product_group"]

    def _agg(period_val):
        sub = df[df[period_col] == period_val]
        return (sub.groupby(group_keys)
                .agg(net_revenue=("net_revenue", "sum"),
                     cogs=("cogs", "sum"),
                     gross_profit=("gross_profit", "sum"))
                .reset_index())

    prev_gp = _agg(prev_period)
    curr_gp = _agg(curr_period)
    merged = prev_gp.merge(curr_gp, on=group_keys, suffixes=("_prev", "_curr"), how="outer").fillna(0)

    merged["rev_delta"]  = merged["net_revenue_curr"] - merged["net_revenue_prev"]
    merged["cogs_delta"] = merged["cogs_curr"] - merged["cogs_prev"]
    merged["gp_delta"]   = merged["gross_profit_curr"] - merged["gross_profit_prev"]
    merged["prev_margin_pct"] = np.where(
        merged["net_revenue_prev"] > 0,
        merged["gross_profit_prev"] / merged["net_revenue_prev"] * 100, 0)
    merged["curr_margin_pct"] = np.where(
        merged["net_revenue_curr"] > 0,
        merged["gross_profit_curr"] / merged["net_revenue_curr"] * 100, 0)
    merged["margin_shift_pp"] = merged["curr_margin_pct"] - merged["prev_margin_pct"]

    return merged.sort_values("gp_delta", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/Users/kajalpatel/Projects/retail-pvm-forecast")
    from src.data_preparation import prepare

    df = prepare("/Users/kajalpatel/Projects/retail-pvm-forecast/data/sales_data.csv")

    # Year-over-year PVM: 2023 vs 2022
    pvm = compute_pvm(df, 2022, 2023, group_keys=["sku", "product_group"])
    print("\n--- PVM (2022 → 2023, top 10) ---")
    print(pvm.head(10).to_string(index=False))

    print("\n--- Aggregate Waterfall ---")
    print(waterfall_summary(pvm))

    print("\n--- Segment Mix Shift ---")
    print(segment_mix_shift(df, 2022, 2023))
