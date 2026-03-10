"""
Visualization & Tableau-export module.

Generates:
  1. Static matplotlib/seaborn charts (saved as PNG)
  2. Interactive Plotly charts (saved as HTML)
  3. Tableau-ready CSV / Excel exports with all analytical outputs

Chart catalogue
---------------
  - Revenue waterfall (PVM bridge)
  - YoY revenue & volume trends (line)
  - SKU-level profitability heatmap
  - Market segment mix donut / bar
  - Forecast vs actuals (line + CI band)
  - Feature importance bar chart
  - Gross-margin bridge bar chart
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/script use

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = {
    "positive":  "#2E86AB",
    "negative":  "#E84855",
    "neutral":   "#A8DADC",
    "highlight": "#F4A261",
    "bg":        "#F8F9FA",
    "grid":      "#DEE2E6",
}
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


def _save(fig, path: Path, dpi: int = 150) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"Saved: {path}")


# ── 1. PVM Waterfall ──────────────────────────────────────────────────────────

def plot_pvm_waterfall(waterfall: pd.Series,
                       prev_period, curr_period,
                       out_path: Path) -> None:
    """Horizontal waterfall bar chart of PVM effects."""
    labels = ["Prior Revenue", "Price Effect", "Volume Effect",
              "Mix Effect", "Current Revenue"]
    base_rev = waterfall["prev_total_revenue"]
    p_eff    = waterfall["price_effect"]
    v_eff    = waterfall["volume_effect"]
    m_eff    = waterfall["mix_effect"]
    curr_rev = waterfall["curr_total_revenue"]

    values  = [base_rev, p_eff, v_eff, m_eff, curr_rev]
    running = [0, base_rev, base_rev + p_eff, base_rev + p_eff + v_eff, 0]

    colors = [PALETTE["neutral"],
              PALETTE["positive"] if p_eff >= 0 else PALETTE["negative"],
              PALETTE["positive"] if v_eff >= 0 else PALETTE["negative"],
              PALETTE["positive"] if m_eff >= 0 else PALETTE["negative"],
              PALETTE["highlight"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    bars = ax.bar(labels, [abs(v) for v in values], bottom=running,
                  color=colors, edgecolor="white", linewidth=0.8, zorder=3)

    for bar, val in zip(bars, values):
        sign = "+" if val >= 0 else ""
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_y() + bar.get_height() + base_rev * 0.005,
                f"{sign}${val:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    ax.set_title(f"PVM Revenue Bridge: {prev_period} → {curr_period}",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Net Revenue")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.5, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    _save(fig, out_path)


# ── 2. Revenue & Volume Trend ──────────────────────────────────────────────────

def plot_annual_trends(df: pd.DataFrame, out_path: Path) -> None:
    annual = (df.groupby("year")
              .agg(net_revenue=("net_revenue", "sum"),
                   volume=("volume", "sum"))
              .reset_index())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.patch.set_facecolor(PALETTE["bg"])

    for ax in (ax1, ax2):
        ax.set_facecolor(PALETTE["bg"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.5)

    ax1.fill_between(annual["year"], annual["net_revenue"],
                     alpha=0.25, color=PALETTE["positive"])
    ax1.plot(annual["year"], annual["net_revenue"],
             color=PALETTE["positive"], linewidth=2.5, marker="o", markersize=5)
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1e6:.0f}M"))
    ax1.set_ylabel("Net Revenue")
    ax1.set_title("Annual Net Revenue & Volume Trends", fontsize=14,
                  fontweight="bold", pad=10)

    ax2.fill_between(annual["year"], annual["volume"],
                     alpha=0.25, color=PALETTE["highlight"])
    ax2.plot(annual["year"], annual["volume"],
             color=PALETTE["highlight"], linewidth=2.5, marker="s", markersize=5)
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
    ax2.set_ylabel("Units Sold")
    ax2.set_xlabel("Year")

    plt.tight_layout()
    _save(fig, out_path)


# ── 3. SKU Profitability Heatmap ──────────────────────────────────────────────

def plot_sku_profitability_heatmap(df: pd.DataFrame, out_path: Path,
                                   top_n_skus: int = 18) -> None:
    annual_sku = (df.groupby(["year", "sku"])
                  .agg(gross_margin_pct=("gross_margin_pct", "mean"))
                  .reset_index())

    top_skus = (df.groupby("sku")["net_revenue"].sum()
                .nlargest(top_n_skus).index.tolist())

    pivot = (annual_sku[annual_sku["sku"].isin(top_skus)]
             .pivot(index="sku", columns="year", values="gross_margin_pct"))

    fig, ax = plt.subplots(figsize=(16, 8))
    fig.patch.set_facecolor(PALETTE["bg"])
    sns.heatmap(pivot, ax=ax, cmap="RdYlGn", center=30,
                annot=True, fmt=".1f", linewidths=0.4,
                cbar_kws={"label": "Gross Margin %"})
    ax.set_title(f"SKU Gross Margin % Heatmap (Top {top_n_skus} by Revenue)",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("SKU")
    plt.tight_layout()
    _save(fig, out_path)


# ── 4. Segment Mix Bar ─────────────────────────────────────────────────────────

def plot_segment_mix(mix_df: pd.DataFrame,
                     prev_period, curr_period,
                     out_path: Path) -> None:
    share_prev = f"share_{prev_period}"
    share_curr = f"share_{curr_period}"
    seg_col    = mix_df.columns[0]  # first col = segment name

    x = np.arange(len(mix_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    ax.bar(x - width / 2, mix_df[share_prev], width,
           label=str(prev_period), color=PALETTE["neutral"], edgecolor="white")
    ax.bar(x + width / 2, mix_df[share_curr], width,
           label=str(curr_period), color=PALETTE["positive"], edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(mix_df[seg_col], rotation=20, ha="right")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylabel("Revenue Share (%)")
    ax.set_title(f"Market Segment Mix: {prev_period} vs {curr_period}",
                 fontsize=14, fontweight="bold", pad=12)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.5)
    plt.tight_layout()
    _save(fig, out_path)


# ── 5. Forecast vs Actuals ────────────────────────────────────────────────────

def plot_forecast_vs_actuals(test_preds: pd.DataFrame,
                             future_preds: pd.DataFrame | None,
                             out_path: Path) -> None:
    monthly_actual = (test_preds.groupby("date")["net_revenue"].sum().reset_index()
                      .rename(columns={"net_revenue": "actual"}))
    monthly_pred   = (test_preds.groupby("date")["predicted_revenue"].sum().reset_index()
                      .rename(columns={"predicted_revenue": "predicted"}))
    merged = monthly_actual.merge(monthly_pred, on="date")

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    ax.plot(merged["date"], merged["actual"],
            label="Actual", color=PALETTE["positive"], linewidth=2)
    ax.plot(merged["date"], merged["predicted"],
            label="Predicted", color=PALETTE["highlight"],
            linewidth=2, linestyle="--")

    if future_preds is not None:
        monthly_future = (future_preds.groupby("date")["predicted_revenue"]
                          .sum().reset_index())
        ax.plot(monthly_future["date"], monthly_future["predicted_revenue"],
                label="Forecast", color=PALETTE["negative"],
                linewidth=2, linestyle=":", marker="o", markersize=4)

    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    ax.set_title("Forecast vs Actuals — Monthly Net Revenue",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Net Revenue")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.5)
    plt.tight_layout()
    _save(fig, out_path)


# ── 6. Feature Importance ─────────────────────────────────────────────────────

def plot_feature_importance(fi_df: pd.DataFrame, out_path: Path,
                             top_n: int = 20) -> None:
    fi_df = fi_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    sns.barplot(data=fi_df, y="feature", x="importance",
                palette="Blues_r", ax=ax)
    ax.set_title(f"Top {top_n} Feature Importances",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, out_path)


# ── 7. Gross Profit Bridge ────────────────────────────────────────────────────

def plot_gp_bridge(gp_bridge: pd.DataFrame,
                   prev_period, curr_period,
                   out_path: Path, top_n: int = 15) -> None:
    top = gp_bridge.nlargest(top_n, "gp_delta").copy()
    colors = [PALETTE["positive"] if v >= 0 else PALETTE["negative"]
              for v in top["gp_delta"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    ax.bar(top["sku"], top["gp_delta"], color=colors, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_title(f"Gross Profit Change by SKU: {prev_period} → {curr_period}",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("SKU")
    ax.set_ylabel("GP Delta ($)")
    ax.tick_params(axis="x", rotation=45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.5)
    plt.tight_layout()
    _save(fig, out_path)


# ── Tableau CSV / Excel exports ───────────────────────────────────────────────

def export_tableau_package(
    df: pd.DataFrame,
    pvm_df: pd.DataFrame,
    rolling_pvm: pd.DataFrame,
    test_preds: pd.DataFrame,
    future_preds: pd.DataFrame,
    gp_bridge: pd.DataFrame,
    mix_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Write all Tableau-ready CSVs and a single Excel workbook."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Monthly aggregated sales ──────────────────────────────────────────────
    monthly = (df.groupby(["year", "month", "quarter", "product_group",
                            "market_segment", "region", "channel"])
               .agg(volume=("volume", "sum"),
                    gross_revenue=("gross_revenue", "sum"),
                    net_revenue=("net_revenue", "sum"),
                    cogs=("cogs", "sum"),
                    gross_profit=("gross_profit", "sum"),
                    discount=("discount", "sum"),
                    avg_unit_price=("unit_price", "mean"),
                    avg_margin_pct=("gross_margin_pct", "mean"))
               .reset_index())
    monthly["date"] = pd.to_datetime({"year": monthly["year"],
                                      "month": monthly["month"], "day": 1})

    exports = {
        "01_monthly_sales.csv":      monthly,
        "02_pvm_latest_year.csv":    pvm_df,
        "03_rolling_annual_pvm.csv": rolling_pvm,
        "04_forecast_test.csv":      test_preds,
        "05_forecast_future.csv":    future_preds,
        "06_gp_bridge.csv":          gp_bridge,
        "07_segment_mix.csv":        mix_df,
    }

    for fname, data in exports.items():
        path = out_dir / fname
        data.to_csv(path, index=False)
        print(f"Exported: {path}  ({len(data):,} rows)")

    # ── Excel workbook (one sheet per export) ─────────────────────────────────
    xl_path = out_dir / "retail_pvm_tableau.xlsx"
    with pd.ExcelWriter(xl_path, engine="openpyxl") as writer:
        for fname, data in exports.items():
            sheet = fname.split(".")[0]  # e.g. "01_monthly_sales"
            data.to_excel(writer, sheet_name=sheet[:31], index=False)
    print(f"Excel workbook: {xl_path}")
