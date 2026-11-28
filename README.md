# 📈 Stocks-Analysis: Leakage-Safe Return Forecasting, Backtesting & Risk Dashboard

A end-to-end, reproducible research project that asks one honest question:

> **Can machine-learning and time-series models predict next-day stock returns better than simply predicting "no change"?**

The project covers five large-cap US stocks (**MSFT, GOOG, AAPL, AMZN, NVDA**), compares ARIMA, Ridge, Random Forest and Gradient Boosting against a **zero-return baseline**, turns predictions into a **costed Buy / Hold-cash backtest**, measures **financial risk**, and exposes everything in an interactive **Streamlit dashboard** with a transparent **Buy / Neutral / Avoid** research signal.

> ⚠️ **Educational project. Not financial advice.** Daily stock returns are extremely noisy; a rigorous result of "no model reliably beats the baseline" is a valid and common finding.

---

## 1. Project idea

Most beginner stock-prediction projects look impressive because of one of three mistakes:

1. **Predicting price instead of return.** Tomorrow's price ≈ today's price, so almost any model gets a tiny error that means nothing.
2. **Data leakage.** Scaling the whole dataset before the train/test split, or using features that contain the day being predicted, produces fantasy accuracy.
3. **No benchmark.** An RMSE number is meaningless without something to compare it to.

This project is built to avoid all three:

| Principle | How it is enforced |
|---|---|
| One target for every model | **Next-day simple return** (ARIMA, Ridge, RF, GB and the baseline all predict the same thing) |
| Past data only | All features are built "as of close *t*" and shifted one day. A unit test deletes/tampers with future prices and checks the features don't change |
| Chronological evaluation | Oldest 80 % of dates train, newest 20 % are an unseen test set. No shuffling |
| Fit on train only | Scaler lives inside a `Pipeline`; ARIMA order and Ridge alpha are chosen on training data only (`TimeSeriesSplit`) |
| A benchmark everything must beat | Zero-return baseline (+ naive price baseline); each model reports RMSE/MAE gain, Diebold–Mariano p-value and a "beats baseline" flag |
| Realistic trading test | Long / cash strategy with commission + slippage, compared with buy-and-hold on the unseen period |

---

## 2. What was wrong with the original notebook (and how it was fixed)

Reviewing `notebooks/legacy_Stocksanalysis.ipynb` (kept in the repo for reference):

| Issue in the original | Fix in this project |
|---|---|
| Only MSFT and GOOG; start dates differ per section (2001, 2005, 2013, 2018) | 5 stocks, one common window (`2015-01-01` → today), adjusted prices |
| Random Forest: `StandardScaler.fit_transform` on the **full** dataset before `train_test_split` | Scaling only inside a training-fitted pipeline; trees need no scaling |
| RF features included the **same-day GOOG return**, and rolling mean/std/RSI/MACD that **include the target day** | Every feature shifted so row *d* only sees data up to close *d−1* |
| RF predicted a daily return but the plot was labelled "prices" | Return-based metrics plus an explicit price-level view |
| ARIMA fitted on the **price level** over the **whole history** (no test set), forecast 10 days ahead | ARIMA(p,0,q) on **returns**, order chosen on train only, one-step-ahead out-of-sample forecasts |
| ARIMA and RF predicted different targets, so they couldn't be compared | Identical target and identical test rows for all models |
| No baseline | Zero-return baseline is the benchmark |
| Back-fill (`bfill`) and interpolation of missing values (uses future data) | Forward-fill only (max 3 days), duplicates dropped, quality report saved |
| Outlier capping and min-max scaling on prices | Not used for modelling; extreme moves are reported, not removed |
| Price axis labelled "INR" | Prices are USD |

The original exploratory work (ADF/KPSS stationarity tests, decomposition, ACF/PACF) is still valuable, and the stationarity insight is reused: **returns are stationary, prices are not**, so the models forecast returns.

---

## 3. Repository structure

```
Stocks-Analysis/
├── README.md
├── requirements.txt
├── run_pipeline.py            # one command: data → EDA → models → backtest → risk → outputs/
├── stockml/
│   ├── config.py              # tickers, dates, costs, thresholds (single source of truth)
│   ├── data.py                # download (adjusted), cache, quality checks, cleaning
│   ├── features.py            # returns, rolling returns/volatility, leakage-safe dataset, chronological split
│   ├── models.py              # baseline, ARIMA, Ridge, Random Forest, Gradient Boosting
│   ├── evaluation.py          # MAE, RMSE, directional accuracy, Diebold–Mariano, model selection
│   ├── backtest.py            # Buy / Hold-cash strategy with costs & slippage
│   ├── risk.py                # volatility, drawdown, VaR, CVaR, Sharpe, equal-weight portfolio
│   ├── signals.py             # transparent Buy / Neutral / Avoid rules
│   ├── eda.py                 # price, return, volatility, correlation, risk-return plots
│   └── pipeline.py            # ties everything together
├── app/streamlit_app.py       # interactive dashboard
├── tests/                     # leakage, split, metrics, backtest, risk, signal, pipeline tests
├── notebooks/legacy_Stocksanalysis.ipynb
├── data/                      # cached prices.csv (git-ignored)
└── outputs/                   # tables + figures written by run_pipeline.py
```

---

## 4. Methodology

### 4.1 Data & preprocessing
* Adjusted close prices (splits + dividends) via `yfinance(auto_adjust=True)`, all tickers over the same window, cached to `data/prices.csv`.
* **Checks:** missing values per ticker, duplicate dates/rows, non-positive prices, moves > 25 % in a day. Report saved to `outputs/data_quality_report.json`.
* **Cleaning:** sort, drop duplicate dates, forward-fill at most 3 days (past-only), keep the common window.
* **Derived series:** daily returns, rolling returns (5/21/63 d), rolling volatility (21/63 d, annualised).

### 4.2 Target and features
* **Target (row *d*):** simple return on day *d* = `close[d]/close[d-1] − 1`.
* **Features (all known at close *d−1*):** 5 lagged returns · rolling mean & volatility of returns (5/10/21 d) · rolling returns (5/21/63 d) · distance from 50-day SMA · 63-day drawdown.

### 4.3 Models
| Model | Notes |
|---|---|
| **Zero-return baseline** | Predicts 0 every day. Identical to the naive price baseline (tomorrow's price = today's price); price-level errors are reported for both |
| **ARIMA(p,0,q)** | (p,q) ≤ 2 by AIC on train returns; parameters frozen, filter updated daily with new observations (no look-ahead) |
| **Ridge** | `StandardScaler → Ridge`, alpha tuned with `TimeSeriesSplit` inside the training set |
| **Random Forest** | 300 shallow trees, `min_samples_leaf=30`, `max_features=0.5` |
| **Gradient Boosting** | Shallow, subsampled, low learning rate. **Kept only if it beats RF's RMSE by ≥ 1 % on a majority of stocks** (rule in `config.py`) |

### 4.4 Evaluation
MAE, RMSE, directional accuracy, price-level MAE/RMSE, % improvement over the baseline, a Diebold–Mariano p-value, and a `Beats baseline` flag (lower MAE **and** RMSE). The zero-return baseline has no directional accuracy (it never predicts a direction).

### 4.5 Backtest
* Signal: predicted return > 0 → **Buy** (hold stock that day), otherwise **Hold cash** (0 % return).
* Timing: the day-*d* signal uses data to close *d−1*, trade at the *d−1* close, earn the day-*d* return.
* Costs: `(commission 5 bp + slippage 5 bp) × |Δposition|`, including entry from cash.
* Benchmark: buy-and-hold with the same entry cost. Test period only (unseen data).

### 4.6 Risk analysis
Annualised volatility · maximum drawdown · historical 1-day VaR 95 % / 99 % · CVaR 95 % · parametric VaR · Sharpe ratio. Computed for each stock and for an **equal-weight, daily-rebalanced portfolio**, over the full history and the test period.

### 4.7 Research signal (Buy / Neutral / Avoid)
Sum of four visible rules; the dashboard shows each rule's contribution:

| Rule | +1 | 0 | −1 |
|---|---|---|---|
| R1 Model forecast (only if the best model reliably beats the baseline) | forecast > +3 bp | within ±3 bp / model not reliable | forecast < −3 bp |
| R2 Trend | close > SMA50 > SMA200 | mixed | close < SMA50 < SMA200 |
| R3 Drawdown | – | within 20 % of 252-day high | > 20 % below high |
| R4 Volatility | – | normal | 21-day vol above its own 90th percentile |

Score ≥ +2 → **BUY**, ≤ −2 → **AVOID**, otherwise **NEUTRAL**. Thresholds live in `config.py`.

---

## 5. Quick start

```bash
git clone https://github.com/sakshi-soni22/Stocks-Analysis.git
cd Stocks-Analysis
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py            # downloads data, trains, backtests, writes outputs/
streamlit run app/streamlit_app.py
pytest -q
```

No internet? `python run_pipeline.py --synthetic` and the dashboard's *synthetic demo data* toggle run the code on fake prices (clearly flagged; results are meaningless).

### Outputs (`outputs/`)
`model_comparison.csv` · `best_model_per_stock.csv` · `backtest_<TICKER>.csv` · `risk_full_period.csv` · `risk_test_period.csv` · `portfolio_returns_test.csv` · `eda_summary.csv` · `data_quality_report.json` · `figures/*.png`

---

## 6. Results

*By `python run_pipeline.py`: *

| **Ticker** | **Best model** | **RMSE** | **RMSE gain vs baseline** | **Directional acc.** | **Beats baseline?** |
| ---------- | -------------- | -------- | ------------------------- | -------------------- | ------------------- |
| MSFT       | Ridge          | 0.018004 | -0.58%                    | 51.88%               | No                  |
| GOOG       | Ridge          | 0.020135 | -0.14%                    | 53.24%               | No                  |
| AAPL       | Ridge          | 0.017613 | +0.12%                    | 53.75%               | Yes                 |
| AMZN       | Random Forest  | 0.021622 | +0.72%                    | 53.07%               | Yes                 |
| NVDA       | ARIMA          | 0.032367 | +0.83%                    | 52.05%               | Yes                 |

Expect gains over the baseline to be **small or absent**. That is the realistic outcome for daily returns of liquid large caps, and reporting it honestly is the point of the project.

---

## 7. Limitations & ideas for future work
* **Model selection on the test set:** "best model per stock" is chosen by test RMSE, which is slightly optimistic. Better: pick on a validation block, report on a final untouched block.
* One train/test split; walk-forward re-training would be more robust.
* Survivorship bias: these five stocks are today's winners. Past returns flatter buy-and-hold.
* Long/cash only, constant position size, no taxes, fixed cost assumption.
* Daily OHLCV-only features; no fundamentals, news or macro data.
* Possible extensions: walk-forward CV, volatility models (GARCH), probability-of-up classifiers, position sizing, more tickers.

## 8. Tech stack
Python · pandas · NumPy · SciPy · scikit-learn · statsmodels · yfinance · matplotlib / seaborn · Plotly · Streamlit · pytest

## 9. Disclaimer
For education and research only. Nothing here is investment advice.
