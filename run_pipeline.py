"""Run the full analysis and write tables + figures to outputs/.

    python run_pipeline.py                  # live data via yfinance
    python run_pipeline.py --synthetic      # offline demo with fake prices
    python run_pipeline.py --no-arima       # skip ARIMA (if statsmodels missing)
"""
import argparse
import json

from stockml.config import CFG, OUTPUT_DIR
from stockml.data import clean_prices, load_prices
from stockml.eda import eda_summary, make_all_plots
from stockml.pipeline import run_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    ap.add_argument("--no-arima", action="store_true")
    a = ap.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "figures").mkdir(exist_ok=True)
    raw, source = load_prices(synthetic=a.synthetic, refresh=a.refresh)
    prices, report = clean_prices(raw)
    print(f"Data source: {source}\nData quality report:\n{json.dumps(report, indent=2)}")
    (OUTPUT_DIR / "data_quality_report.json").write_text(json.dumps(report, indent=2))

    eda_summary(prices).to_csv(OUTPUT_DIR / "eda_summary.csv")
    make_all_plots(prices, OUTPUT_DIR / "figures")

    res = run_all(prices, CFG, use_arima=not a.no_arima)
    res["comparison"].to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    res["best"].to_csv(OUTPUT_DIR / "best_model_per_stock.csv", index=False)
    res["risk_full"].to_csv(OUTPUT_DIR / "risk_full_period.csv")
    res["risk_test"].to_csv(OUTPUT_DIR / "risk_test_period.csv")
    res["portfolio_curves"].to_csv(OUTPUT_DIR / "portfolio_returns_test.csv")
    for t, r in res["per_ticker"].items():
        r["bt_stats"].to_csv(OUTPUT_DIR / f"backtest_{t}.csv")

    print("\n=== Model comparison (test set) ===")
    cols = ["Ticker", "Model", "MAE", "RMSE", "Directional acc.", "RMSE gain vs baseline (%)", "Beats baseline"]
    print(res["comparison"][cols].round(5).to_string(index=False))
    print("\n=== Best model per stock ===\n", res["best"].round(5).to_string(index=False))
    g = res["gb_decision"]
    print(f"\nGradient Boosting kept: {g['kept']} (beat RF by >= {CFG.gb_min_improvement:.0%} on {g['wins']}/{g['n']} stocks)")
    print("\n=== Research signals ===")
    for t, s in res["signals"].items():
        print(t, s["label"], s["score"])
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
