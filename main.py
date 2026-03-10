"""
Retail Sales Forecasting & PVM Analysis — Master Orchestrator
=============================================================

Usage
-----
  # 1. Generate synthetic data (first run only)
  python main.py --generate-data

  # 2. Run full pipeline
  python main.py

  # 3. Custom options
  python main.py --model gradient_boost --test-years 3 --forecast-months 24
"""

import argparse
import sys
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent
DATA_DIR   = ROOT / "data"
SRC_DIR    = ROOT / "src"
OUT_DIR    = ROOT / "outputs"
CHARTS_DIR = OUT_DIR / "charts"
MODELS_DIR = OUT_DIR / "models"
TABLEAU_DIR = OUT_DIR / "tableau"
DATA_FILE  = DATA_DIR / "sales_data.csv"

sys.path.insert(0, str(ROOT))


# ── Pipeline steps ─────────────────────────────────────────────────────────────

def step_generate_data() -> None:
    print("\n" + "=" * 60)
    print("STEP 0: Generate Synthetic Sales Data")
    print("=" * 60)
    from data.generate_sample_data import generate_sales_data
    df = generate_sales_data(start_year=2003, end_year=2024)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_FILE, index=False)
    print(f"Data written to {DATA_FILE}  ({len(df):,} rows)")


def step_prepare_data():
    print("\n" + "=" * 60)
    print("STEP 1: Data Preparation")
    print("=" * 60)
    from src.data_preparation import prepare
    df = prepare(DATA_FILE)
    print(f"Prepared dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def step_pvm_analysis(df, prev_year: int, curr_year: int):
    print("\n" + "=" * 60)
    print(f"STEP 2: PVM Analysis ({prev_year} → {curr_year})")
    print("=" * 60)
    from src.pvm_analysis import (
        compute_pvm, waterfall_summary,
        rolling_annual_pvm, segment_mix_shift, gross_profit_bridge,
    )

    # SKU-level PVM
    pvm_df = compute_pvm(df, prev_year, curr_year,
                         group_keys=["sku", "product_group"])
    print(f"\nPVM results: {len(pvm_df)} SKU rows")
    print(pvm_df.head(8).to_string(index=False))

    # Waterfall summary
    wf = waterfall_summary(pvm_df)
    print("\n--- Aggregate Waterfall ---")
    print(wf.to_string())

    # Rolling annual PVM (all year pairs)
    rolling_pvm = rolling_annual_pvm(df, group_keys=["sku", "product_group"])
    print(f"\nRolling PVM: {len(rolling_pvm):,} rows across all year pairs")

    # Segment mix shift
    mix_df = segment_mix_shift(df, prev_year, curr_year)
    print("\n--- Segment Mix Shift ---")
    print(mix_df.to_string(index=False))

    # GP bridge
    gp_bridge = gross_profit_bridge(df, prev_year, curr_year,
                                    group_keys=["sku", "product_group"])
    print(f"\nGP Bridge: {len(gp_bridge)} rows")

    return pvm_df, wf, rolling_pvm, mix_df, gp_bridge


def step_forecasting(df, model_type: str, test_years: int, forecast_months: int):
    print("\n" + "=" * 60)
    print("STEP 3: Sales Forecasting")
    print("=" * 60)
    from src.forecasting import train_models, forecast_future, feature_importance
    from src.forecasting import build_feature_matrix

    results = train_models(df, model_type=model_type,
                           test_years=test_years,
                           save_dir=MODELS_DIR)

    print(f"\nBest model: {results['best_name']}")
    print("\nAll model metrics:")
    print(results["metrics"].to_string(index=False))

    # Feature importance
    X_train, _, enc = build_feature_matrix(df, fit_encoder=True)
    fi_df = feature_importance(results["best_model"], X_train)
    print("\nTop 10 features:")
    print(fi_df.head(10).to_string(index=False))

    # Future forecast
    print(f"\nGenerating {forecast_months}-month forward forecast …")
    future_preds = forecast_future(df, results["best_model"],
                                   results["encoder"],
                                   n_months=forecast_months)
    print(f"Future forecast rows: {len(future_preds):,}")

    return results, fi_df, future_preds


def step_visualize(df, pvm_df, wf, rolling_pvm, mix_df, gp_bridge,
                   results, fi_df, future_preds,
                   prev_year: int, curr_year: int) -> None:
    print("\n" + "=" * 60)
    print("STEP 4: Visualization & Tableau Export")
    print("=" * 60)
    from src.visualization import (
        plot_pvm_waterfall, plot_annual_trends,
        plot_sku_profitability_heatmap, plot_segment_mix,
        plot_forecast_vs_actuals, plot_feature_importance,
        plot_gp_bridge, export_tableau_package,
    )

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_pvm_waterfall(wf, prev_year, curr_year,
                       CHARTS_DIR / "01_pvm_waterfall.png")

    plot_annual_trends(df, CHARTS_DIR / "02_annual_trends.png")

    plot_sku_profitability_heatmap(df,
                                   CHARTS_DIR / "03_sku_margin_heatmap.png")

    plot_segment_mix(mix_df, prev_year, curr_year,
                     CHARTS_DIR / "04_segment_mix.png")

    plot_forecast_vs_actuals(results["test_preds"], future_preds,
                             CHARTS_DIR / "05_forecast_vs_actuals.png")

    plot_feature_importance(fi_df, CHARTS_DIR / "06_feature_importance.png")

    plot_gp_bridge(gp_bridge, prev_year, curr_year,
                   CHARTS_DIR / "07_gp_bridge.png")

    export_tableau_package(
        df=df,
        pvm_df=pvm_df,
        rolling_pvm=rolling_pvm,
        test_preds=results["test_preds"],
        future_preds=future_preds,
        gp_bridge=gp_bridge,
        mix_df=mix_df,
        out_dir=TABLEAU_DIR,
    )


# ── CLI entry point ────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Retail PVM Forecast Pipeline")
    p.add_argument("--generate-data", action="store_true",
                   help="Generate synthetic data before running the pipeline")
    p.add_argument("--prev-year", type=int, default=2022,
                   help="Base year for PVM comparison (default: 2022)")
    p.add_argument("--curr-year", type=int, default=2023,
                   help="Current year for PVM comparison (default: 2023)")
    p.add_argument("--model", default="all",
                   choices=["linear", "random_forest", "gradient_boost", "all"],
                   help="Model(s) to train (default: all)")
    p.add_argument("--test-years", type=int, default=2,
                   help="Years reserved for test set (default: 2)")
    p.add_argument("--forecast-months", type=int, default=12,
                   help="Months to forecast into the future (default: 12)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.generate_data or not DATA_FILE.exists():
        step_generate_data()

    df = step_prepare_data()

    pvm_df, wf, rolling_pvm, mix_df, gp_bridge = step_pvm_analysis(
        df, args.prev_year, args.curr_year
    )

    results, fi_df, future_preds = step_forecasting(
        df, args.model, args.test_years, args.forecast_months
    )

    step_visualize(
        df, pvm_df, wf, rolling_pvm, mix_df, gp_bridge,
        results, fi_df, future_preds,
        args.prev_year, args.curr_year,
    )

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"  Charts : {CHARTS_DIR}")
    print(f"  Tableau: {TABLEAU_DIR}")
    print(f"  Models : {MODELS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
