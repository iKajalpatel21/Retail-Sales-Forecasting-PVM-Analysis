"""
Retail Sales Forecasting & PVM Analysis — Streamlit Dashboard
=============================================================

Run with:
    streamlit run dashboard.py

Options (sidebar):
  - Prev / Curr year for PVM comparison
  - Forecast model selection
  - Number of months to forecast
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

DATA_FILE  = ROOT / "data" / "sales_data.csv"
MODELS_DIR = ROOT / "outputs" / "models"

st.set_page_config(
    page_title="Retail PVM Forecast",
    page_icon="📊",
    layout="wide",
)

PALETTE = {
    "positive":  "#2E86AB",
    "negative":  "#E84855",
    "neutral":   "#A8DADC",
    "highlight": "#F4A261",
}


# ── Data loading & pipeline (cached) ─────────────────────────────────────────

@st.cache_data(show_spinner="Loading & preparing data…")
def load_data():
    from src.data_preparation import prepare
    return prepare(DATA_FILE)


@st.cache_data(show_spinner="Running PVM analysis…")
def run_pvm(_df, prev_year: int, curr_year: int):
    from src.pvm_analysis import (
        compute_pvm, waterfall_summary,
        rolling_annual_pvm, segment_mix_shift, gross_profit_bridge,
    )
    pvm_df     = compute_pvm(_df, prev_year, curr_year, group_keys=["sku", "product_group"])
    wf         = waterfall_summary(pvm_df)
    rolling    = rolling_annual_pvm(_df, group_keys=["sku", "product_group"])
    mix_df     = segment_mix_shift(_df, prev_year, curr_year)
    gp_bridge  = gross_profit_bridge(_df, prev_year, curr_year, group_keys=["sku", "product_group"])
    return pvm_df, wf, rolling, mix_df, gp_bridge


@st.cache_data(show_spinner="Training forecast models…")
def run_forecasting(_df, model_type: str, test_years: int, forecast_months: int):
    from src.forecasting import train_models, forecast_future, feature_importance, build_feature_matrix
    results      = train_models(_df, model_type=model_type, test_years=test_years, save_dir=MODELS_DIR)
    X_train, _, _ = build_feature_matrix(_df, fit_encoder=True)
    fi_df        = feature_importance(results["best_model"], X_train)
    future_preds = forecast_future(_df, results["best_model"], results["encoder"], n_months=forecast_months)
    return results, fi_df, future_preds


# ── Plotly chart builders ─────────────────────────────────────────────────────

def fig_pvm_waterfall(wf: pd.Series, prev_year: int, curr_year: int) -> go.Figure:
    base   = wf["prev_total_revenue"]
    p_eff  = wf["price_effect"]
    v_eff  = wf["volume_effect"]
    m_eff  = wf["mix_effect"]
    curr   = wf["curr_total_revenue"]

    fig = go.Figure(go.Waterfall(
        name="PVM",
        orientation="v",
        measure=["absolute", "relative", "relative", "relative", "total"],
        x=["Prior Revenue", "Price Effect", "Volume Effect", "Mix Effect", "Current Revenue"],
        y=[base, p_eff, v_eff, m_eff, curr],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        increasing={"marker": {"color": PALETTE["positive"]}},
        decreasing={"marker": {"color": PALETTE["negative"]}},
        totals={"marker": {"color": PALETTE["highlight"]}},
        text=[f"${v/1e6:.2f}M" for v in [base, p_eff, v_eff, m_eff, curr]],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"PVM Revenue Bridge: {prev_year} → {curr_year}",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        showlegend=False,
        height=420,
    )
    return fig


def fig_annual_trends(df: pd.DataFrame) -> go.Figure:
    annual = (df.groupby("year")
              .agg(net_revenue=("net_revenue", "sum"), volume=("volume", "sum"))
              .reset_index())

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=annual["year"], y=annual["net_revenue"],
        name="Net Revenue", mode="lines+markers",
        line=dict(color=PALETTE["positive"], width=2.5),
        yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        x=annual["year"], y=annual["volume"],
        name="Volume (units)", mode="lines+markers",
        line=dict(color=PALETTE["highlight"], width=2.5, dash="dot"),
        yaxis="y2",
    ))
    fig.update_layout(
        title="Annual Net Revenue & Volume Trends",
        yaxis=dict(title="Net Revenue ($)", tickprefix="$", tickformat=",.0f"),
        yaxis2=dict(title="Units Sold", overlaying="y", side="right", tickformat=",.0f"),
        legend=dict(x=0.01, y=0.99),
        height=400,
    )
    return fig


def fig_sku_heatmap(df: pd.DataFrame, top_n: int = 18) -> go.Figure:
    annual_sku = (df.groupby(["year", "sku"])
                  .agg(gross_margin_pct=("gross_margin_pct", "mean"))
                  .reset_index())
    top_skus = df.groupby("sku")["net_revenue"].sum().nlargest(top_n).index.tolist()
    pivot = (annual_sku[annual_sku["sku"].isin(top_skus)]
             .pivot(index="sku", columns="year", values="gross_margin_pct"))

    fig = px.imshow(
        pivot,
        color_continuous_scale="RdYlGn",
        zmin=0, zmax=60,
        text_auto=".1f",
        aspect="auto",
        title=f"SKU Gross Margin % Heatmap (Top {top_n} by Revenue)",
        labels=dict(color="Gross Margin %"),
    )
    fig.update_layout(height=500)
    return fig


def fig_segment_mix(mix_df: pd.DataFrame, prev_year: int, curr_year: int) -> go.Figure:
    seg_col    = mix_df.columns[0]
    share_prev = f"share_{prev_year}"
    share_curr = f"share_{curr_year}"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name=str(prev_year), x=mix_df[seg_col], y=mix_df[share_prev],
        marker_color=PALETTE["neutral"],
    ))
    fig.add_trace(go.Bar(
        name=str(curr_year), x=mix_df[seg_col], y=mix_df[share_curr],
        marker_color=PALETTE["positive"],
    ))
    fig.update_layout(
        barmode="group",
        title=f"Market Segment Mix: {prev_year} vs {curr_year}",
        yaxis=dict(title="Revenue Share (%)", ticksuffix="%"),
        height=420,
    )
    return fig


def fig_forecast_vs_actuals(test_preds: pd.DataFrame, future_preds: pd.DataFrame) -> go.Figure:
    monthly_actual = (test_preds.groupby("date")["net_revenue"].sum().reset_index()
                      .rename(columns={"net_revenue": "actual"}))
    monthly_pred   = (test_preds.groupby("date")["predicted_revenue"].sum().reset_index()
                      .rename(columns={"predicted_revenue": "predicted"}))
    merged = monthly_actual.merge(monthly_pred, on="date")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=merged["date"], y=merged["actual"],
        name="Actual", mode="lines",
        line=dict(color=PALETTE["positive"], width=2),
    ))
    fig.add_trace(go.Scatter(
        x=merged["date"], y=merged["predicted"],
        name="Predicted (test)", mode="lines",
        line=dict(color=PALETTE["highlight"], width=2, dash="dash"),
    ))
    if future_preds is not None:
        monthly_future = future_preds.groupby("date")["predicted_revenue"].sum().reset_index()
        fig.add_trace(go.Scatter(
            x=monthly_future["date"], y=monthly_future["predicted_revenue"],
            name="Forecast", mode="lines+markers",
            line=dict(color=PALETTE["negative"], width=2, dash="dot"),
            marker=dict(size=5),
        ))
    fig.update_layout(
        title="Forecast vs Actuals — Monthly Net Revenue",
        yaxis=dict(title="Net Revenue ($)", tickprefix="$", tickformat=",.0f"),
        xaxis_title="Date",
        height=420,
        legend=dict(x=0.01, y=0.99),
    )
    return fig


def fig_feature_importance(fi_df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    fi = fi_df.head(top_n).sort_values("importance")
    fig = px.bar(
        fi, x="importance", y="feature",
        orientation="h",
        title=f"Top {top_n} Feature Importances",
        color="importance",
        color_continuous_scale="Blues",
    )
    fig.update_layout(height=480, coloraxis_showscale=False, yaxis_title="")
    return fig


def fig_gp_bridge(gp_bridge: pd.DataFrame, prev_year: int, curr_year: int, top_n: int = 15) -> go.Figure:
    top = gp_bridge.nlargest(top_n, "gp_delta").copy()
    colors = [PALETTE["positive"] if v >= 0 else PALETTE["negative"] for v in top["gp_delta"]]
    fig = go.Figure(go.Bar(
        x=top["sku"], y=top["gp_delta"],
        marker_color=colors,
        text=[f"${v:,.0f}" for v in top["gp_delta"]],
        textposition="outside",
    ))
    fig.add_hline(y=0, line_color="black", line_width=0.8)
    fig.update_layout(
        title=f"Gross Profit Change by SKU: {prev_year} → {curr_year}",
        yaxis=dict(title="GP Delta ($)", tickprefix="$", tickformat=",.0f"),
        xaxis_title="SKU",
        height=420,
    )
    return fig


# ── KPI metric cards ──────────────────────────────────────────────────────────

def render_kpis(df: pd.DataFrame, wf: pd.Series, curr_year: int):
    curr_rev   = wf["curr_total_revenue"]
    delta_rev  = wf["total_delta_revenue"]
    growth_pct = wf["total_growth_pct"]

    curr_vol   = df[df["year"] == curr_year]["volume"].sum()
    prev_vol   = df[df["year"] == curr_year - 1]["volume"].sum()
    vol_growth = (curr_vol - prev_vol) / prev_vol * 100 if prev_vol else 0

    curr_margin = df[df["year"] == curr_year]["gross_margin_pct"].mean()
    prev_margin = df[df["year"] == curr_year - 1]["gross_margin_pct"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        f"{curr_year} Net Revenue",
        f"${curr_rev/1e6:.1f}M",
        f"${delta_rev/1e6:+.1f}M vs {curr_year - 1}",
    )
    col2.metric(
        "Revenue Growth",
        f"{growth_pct:+.1f}%",
        f"Price {wf['price_effect_pct']:+.1f}pp  |  Vol {wf['volume_effect_pct']:+.1f}pp",
    )
    col3.metric(
        f"{curr_year} Volume",
        f"{curr_vol/1e6:.2f}M units",
        f"{vol_growth:+.1f}% YoY",
    )
    col4.metric(
        f"{curr_year} Avg Gross Margin",
        f"{curr_margin:.1f}%",
        f"{curr_margin - prev_margin:+.1f}pp vs {curr_year - 1}",
    )


# ── Main app ──────────────────────────────────────────────────────────────────

def main():
    st.title("Retail Sales Forecasting & PVM Analysis")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Settings")

        if not DATA_FILE.exists():
            st.warning("No data file found. Generating synthetic data…")
            from data.generate_sample_data import generate_sales_data
            DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
            df_raw = generate_sales_data(start_year=2003, end_year=2024)
            df_raw.to_csv(DATA_FILE, index=False)
            st.success(f"Generated {len(df_raw):,} rows → {DATA_FILE.name}")

        st.subheader("PVM Comparison")
        prev_year = st.number_input("Prior year",  min_value=2004, max_value=2023, value=2022)
        curr_year = st.number_input("Current year", min_value=2005, max_value=2024, value=2023)
        if curr_year <= prev_year:
            st.error("Current year must be greater than Prior year.")
            st.stop()

        st.subheader("Forecasting")
        model_type = st.selectbox(
            "Model",
            options=["all", "gradient_boost", "random_forest", "linear"],
            index=0,
        )
        forecast_months = st.slider("Forecast horizon (months)", 6, 36, 12, step=6)
        test_years = st.slider("Test set (years)", 1, 4, 2)

        run_btn = st.button("Run pipeline", type="primary", use_container_width=True)

    # ── Load data (always) ────────────────────────────────────────────────────
    if not DATA_FILE.exists():
        st.info("Use the sidebar to generate data first.")
        st.stop()

    df = load_data()

    available_years = sorted(df["year"].unique())
    if prev_year not in available_years or curr_year not in available_years:
        st.error(f"Years {prev_year}/{curr_year} not in dataset ({available_years[0]}–{available_years[-1]}).")
        st.stop()

    # ── Run analysis ──────────────────────────────────────────────────────────
    with st.spinner("Running PVM analysis…"):
        pvm_df, wf, rolling_pvm, mix_df, gp_bridge = run_pvm(df, prev_year, curr_year)

    with st.spinner("Running forecasting (this may take a minute on first run)…"):
        results, fi_df, future_preds = run_forecasting(df, model_type, test_years, forecast_months)

    # ── KPIs ──────────────────────────────────────────────────────────────────
    render_kpis(df, wf, curr_year)
    st.divider()

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "PVM Deep Dive", "Forecasting", "SKU Analysis"])

    with tab1:
        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(fig_pvm_waterfall(wf, prev_year, curr_year), use_container_width=True)
        with col_r:
            st.plotly_chart(fig_annual_trends(df), use_container_width=True)

        st.subheader("PVM Summary")
        summary_data = {
            "Metric": ["Prior Revenue", "Current Revenue", "Total Change",
                       "Price Effect", "Volume Effect", "Mix Effect",
                       "Price Effect %", "Volume Effect %", "Mix Effect %", "Total Growth %"],
            "Value": [
                f"${wf['prev_total_revenue']/1e6:.2f}M",
                f"${wf['curr_total_revenue']/1e6:.2f}M",
                f"${wf['total_delta_revenue']/1e6:+.2f}M",
                f"${wf['price_effect']/1e6:+.2f}M",
                f"${wf['volume_effect']/1e6:+.2f}M",
                f"${wf['mix_effect']/1e6:+.2f}M",
                f"{wf['price_effect_pct']:+.1f}%",
                f"{wf['volume_effect_pct']:+.1f}%",
                f"{wf['mix_effect_pct']:+.1f}%",
                f"{wf['total_growth_pct']:+.1f}%",
            ],
        }
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

    with tab2:
        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(fig_segment_mix(mix_df, prev_year, curr_year), use_container_width=True)
        with col_r:
            st.plotly_chart(fig_gp_bridge(gp_bridge, prev_year, curr_year), use_container_width=True)

        st.subheader(f"SKU-level PVM: {prev_year} → {curr_year}")
        display_cols = ["sku", "product_group", "prev_rev", "curr_rev",
                        "total_delta_rev", "price_effect", "volume_effect", "mix_effect"]
        st.dataframe(
            pvm_df[display_cols].style.format({
                "prev_rev": "${:,.0f}", "curr_rev": "${:,.0f}",
                "total_delta_rev": "${:+,.0f}", "price_effect": "${:+,.0f}",
                "volume_effect": "${:+,.0f}", "mix_effect": "${:+,.0f}",
            }),
            use_container_width=True, height=400,
        )

        st.subheader("Rolling Annual PVM")
        st.caption("Price / Volume / Mix effects for every consecutive year pair")
        st.dataframe(rolling_pvm.head(200), use_container_width=True, height=300)

    with tab3:
        st.subheader("Model Performance")
        st.dataframe(results["metrics"], use_container_width=True, hide_index=True)
        st.caption(f"Best model: **{results['best_name']}**")

        st.plotly_chart(
            fig_forecast_vs_actuals(results["test_preds"], future_preds),
            use_container_width=True,
        )
        st.plotly_chart(fig_feature_importance(fi_df), use_container_width=True)

        st.subheader(f"Future Forecast ({forecast_months} months)")
        monthly_future = (future_preds.groupby("date")["predicted_revenue"]
                          .sum().reset_index()
                          .rename(columns={"predicted_revenue": "Forecast Revenue ($)"}))
        monthly_future["Forecast Revenue ($)"] = monthly_future["Forecast Revenue ($)"].map("${:,.0f}".format)
        st.dataframe(monthly_future, use_container_width=True, hide_index=True)

    with tab4:
        st.plotly_chart(fig_sku_heatmap(df), use_container_width=True)

        st.subheader("Top SKUs by Revenue")
        top_skus = (df.groupby(["sku", "product_group"])
                    .agg(
                        total_revenue=("net_revenue", "sum"),
                        total_volume=("volume", "sum"),
                        avg_price=("unit_price", "mean"),
                        avg_margin=("gross_margin_pct", "mean"),
                    )
                    .reset_index()
                    .sort_values("total_revenue", ascending=False)
                    .head(30))
        st.dataframe(
            top_skus.style.format({
                "total_revenue": "${:,.0f}", "total_volume": "{:,.0f}",
                "avg_price": "${:.2f}", "avg_margin": "{:.1f}%",
            }),
            use_container_width=True, height=400, hide_index=True,
        )


if __name__ == "__main__":
    main()
