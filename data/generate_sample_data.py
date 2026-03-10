"""
Generate 20+ years of synthetic retail sales data for PVM analysis and forecasting.
Covers multiple SKUs, product groups, market segments, and geographies.
"""

import numpy as np
import pandas as pd
from datetime import date

RNG = np.random.default_rng(42)

# ── Dimensions ────────────────────────────────────────────────────────────────
PRODUCT_GROUPS = ["Electronics", "Apparel", "Grocery", "Home & Garden", "Sporting Goods"]

SKUS = {
    "Electronics":    ["SKU-E001", "SKU-E002", "SKU-E003", "SKU-E004"],
    "Apparel":        ["SKU-A001", "SKU-A002", "SKU-A003"],
    "Grocery":        ["SKU-G001", "SKU-G002", "SKU-G003", "SKU-G004", "SKU-G005"],
    "Home & Garden":  ["SKU-H001", "SKU-H002", "SKU-H003"],
    "Sporting Goods": ["SKU-S001", "SKU-S002", "SKU-S003"],
}

SEGMENTS  = ["Enterprise", "SMB", "Consumer", "Government"]
REGIONS   = ["North", "South", "East", "West", "Central"]
CHANNELS  = ["Online", "Retail Store", "Wholesale", "Direct Sales"]

# ── Base economics per SKU ────────────────────────────────────────────────────
BASE_PRICE = {
    "SKU-E001": 899.99,  "SKU-E002": 1299.99, "SKU-E003": 499.99,  "SKU-E004": 249.99,
    "SKU-A001": 79.99,   "SKU-A002": 129.99,  "SKU-A003": 49.99,
    "SKU-G001": 12.99,   "SKU-G002": 8.99,    "SKU-G003": 15.99,   "SKU-G004": 5.99,   "SKU-G005": 22.99,
    "SKU-H001": 199.99,  "SKU-H002": 349.99,  "SKU-H003": 89.99,
    "SKU-S001": 159.99,  "SKU-S002": 89.99,   "SKU-S003": 299.99,
}

BASE_VOLUME = {
    "SKU-E001": 500,  "SKU-E002": 300,  "SKU-E003": 800,  "SKU-E004": 1200,
    "SKU-A001": 2000, "SKU-A002": 1500, "SKU-A003": 3000,
    "SKU-G001": 5000, "SKU-G002": 6000, "SKU-G003": 4500, "SKU-G004": 8000, "SKU-G005": 3500,
    "SKU-H001": 1000, "SKU-H002": 600,  "SKU-H003": 1800,
    "SKU-S001": 1200, "SKU-S002": 2000, "SKU-S003": 700,
}

COST_RATIO = {  # COGS as fraction of base price
    "SKU-E001": 0.55, "SKU-E002": 0.50, "SKU-E003": 0.58, "SKU-E004": 0.60,
    "SKU-A001": 0.40, "SKU-A002": 0.42, "SKU-A003": 0.38,
    "SKU-G001": 0.65, "SKU-G002": 0.68, "SKU-G003": 0.63, "SKU-G004": 0.70, "SKU-G005": 0.62,
    "SKU-H001": 0.52, "SKU-H002": 0.55, "SKU-H003": 0.48,
    "SKU-S001": 0.50, "SKU-S002": 0.53, "SKU-S003": 0.48,
}

# ── Trend & seasonality ───────────────────────────────────────────────────────
ANNUAL_PRICE_DRIFT = {  # average annual price change
    "Electronics": -0.04, "Apparel": 0.02, "Grocery": 0.03,
    "Home & Garden": 0.015, "Sporting Goods": 0.01,
}
ANNUAL_VOLUME_GROWTH = {
    "Electronics": 0.06, "Apparel": 0.03, "Grocery": 0.02,
    "Home & Garden": 0.04, "Sporting Goods": 0.05,
}
SEASONALITY = {  # monthly multiplier (index 0 = Jan)
    "Electronics":    [0.80, 0.72, 0.78, 0.82, 0.88, 0.90, 0.95, 0.98, 1.00, 1.05, 1.25, 1.87],
    "Apparel":        [0.75, 0.78, 0.95, 1.10, 1.05, 0.90, 0.85, 1.00, 1.10, 1.05, 1.15, 1.32],
    "Grocery":        [1.05, 0.95, 1.00, 1.02, 1.05, 1.08, 1.10, 1.08, 1.02, 1.00, 1.10, 1.15],
    "Home & Garden":  [0.60, 0.65, 0.90, 1.20, 1.35, 1.30, 1.25, 1.20, 1.00, 0.85, 0.70, 0.60],
    "Sporting Goods": [0.85, 0.80, 0.90, 0.95, 1.10, 1.20, 1.25, 1.20, 1.05, 0.95, 0.90, 0.85],
}


def _recession_factor(year: int, month: int) -> float:
    """Simulate macroeconomic shocks (2008–09 crisis, 2020 COVID)."""
    if 2008 <= year <= 2009:
        return 0.85 if year == 2008 and month >= 9 else (0.78 if year == 2009 else 1.0)
    if year == 2020:
        return 0.60 if month in (3, 4) else (0.75 if month in (5, 6) else 0.92)
    if year == 2021:
        return 1.10  # post-COVID rebound
    return 1.0


def _promo_factor(month: int) -> float:
    """Random promotional lift in certain months."""
    if month in (11, 12):
        return RNG.uniform(1.05, 1.20)
    if month in (6, 7):
        return RNG.uniform(1.02, 1.10)
    return 1.0


def generate_sales_data(start_year: int = 2003, end_year: int = 2024) -> pd.DataFrame:
    records = []

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            year_idx   = year - start_year
            recession  = _recession_factor(year, month)
            promo      = _promo_factor(month)

            for group, skus in SKUS.items():
                season_mult = SEASONALITY[group][month - 1]
                p_drift     = (1 + ANNUAL_PRICE_DRIFT[group])  ** year_idx
                v_growth    = (1 + ANNUAL_VOLUME_GROWTH[group]) ** year_idx

                for sku in skus:
                    for segment in SEGMENTS:
                        for region in REGIONS:
                            for channel in CHANNELS:
                                # ── Price ────────────────────────────────
                                seg_price_adj = {"Enterprise": 0.90, "SMB": 1.00,
                                                 "Consumer": 1.05, "Government": 0.88}[segment]
                                chn_price_adj = {"Online": 0.97, "Retail Store": 1.03,
                                                 "Wholesale": 0.85, "Direct Sales": 0.95}[channel]
                                price = (BASE_PRICE[sku]
                                         * p_drift
                                         * seg_price_adj
                                         * chn_price_adj
                                         * RNG.uniform(0.97, 1.03))

                                # ── Volume ───────────────────────────────
                                seg_vol_adj = {"Enterprise": 0.30, "SMB": 0.50,
                                               "Consumer": 1.00, "Government": 0.20}[segment]
                                chn_vol_adj = {"Online": 1.20, "Retail Store": 1.00,
                                               "Wholesale": 0.80, "Direct Sales": 0.60}[channel]
                                reg_vol_adj = {"North": 0.90, "South": 1.05, "East": 1.10,
                                               "West": 1.15, "Central": 0.80}[region]
                                volume = max(0, int(
                                    BASE_VOLUME[sku]
                                    * v_growth
                                    * season_mult
                                    * seg_vol_adj
                                    * chn_vol_adj
                                    * reg_vol_adj
                                    * recession
                                    * promo
                                    * RNG.uniform(0.88, 1.12)
                                ))

                                if volume == 0:
                                    continue

                                revenue  = round(price * volume, 2)
                                cogs     = round(BASE_PRICE[sku] * COST_RATIO[sku] * volume, 2)
                                discount = round(revenue * RNG.uniform(0.00, 0.08), 2)
                                net_rev  = round(revenue - discount, 2)
                                gross_p  = round(net_rev - cogs, 2)

                                records.append({
                                    "date":            date(year, month, 1),
                                    "year":            year,
                                    "month":           month,
                                    "quarter":         f"Q{(month - 1) // 3 + 1}",
                                    "sku":             sku,
                                    "product_group":   group,
                                    "market_segment":  segment,
                                    "region":          region,
                                    "channel":         channel,
                                    "unit_price":      round(price, 2),
                                    "volume":          volume,
                                    "gross_revenue":   revenue,
                                    "discount":        discount,
                                    "net_revenue":     net_rev,
                                    "cogs":            cogs,
                                    "gross_profit":    gross_p,
                                    "gross_margin_pct": round(gross_p / net_rev * 100, 2) if net_rev else 0,
                                })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "sku", "market_segment", "region", "channel"]).reset_index(drop=True)
    print(f"Generated {len(df):,} rows covering {start_year}–{end_year}.")
    return df


if __name__ == "__main__":
    df = generate_sales_data()
    out = "/Users/kajalpatel/Projects/retail-pvm-forecast/data/sales_data.csv"
    df.to_csv(out, index=False)
    print(f"Saved to {out}")
    print(df.head())
