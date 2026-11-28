"""Interactive research dashboard.   Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from stockml.config import CFG
from stockml.data import clean_prices, load_prices
from stockml.features import daily_returns, rolling_volatility
from stockml.models import BASELINE
from stockml.pipeline import run_all
from stockml.risk import drawdown_series

st.set_page_config(page_title="Stock Research Dashboard", page_icon="📈", layout="wide")

try:
    import statsmodels  # noqa: F401
    HAS_ARIMA = True
except ImportError:
    HAS_ARIMA = False


@st.cache_data(show_spinner="Loading prices...")
def get_prices(synthetic: bool, refresh_token: int):
    raw, source = load_prices(synthetic=synthetic, refresh=bool(refresh_token))
    clean, report = clean_prices(raw)
    return clean, source, report


@st.cache_data(show_spinner="Training models on all five stocks (first run takes a minute)...")
def get_results(prices: pd.DataFrame, use_arima: bool):
    return run_all(prices, CFG, use_arima=use_arima)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Controls")
synthetic = st.sidebar.toggle("Use synthetic demo data (offline)", value=False)
if "refresh" not in st.session_state:
    st.session_state.refresh = 0
if st.sidebar.button("Re-download prices"):
    st.session_state.refresh += 1
try:
    prices, source, report = get_prices(synthetic, st.session_state.refresh)
except Exception as e:  # no internet and no cache
    st.error(f"Could not load data: {e}\n\nTick 'Use synthetic demo data' to try the app offline.")
    st.stop()
if source == "synthetic":
    st.warning("SYNTHETIC data: results are meaningless and for demonstration only.")
if not HAS_ARIMA:
    st.sidebar.info("statsmodels not installed: ARIMA skipped.")

ticker = st.sidebar.selectbox("Stock", list(prices.columns))
res = get_results(prices, HAS_ARIMA)
R = res["per_ticker"][ticker]
st.sidebar.caption(f"Data: {source} | {prices.index[0].date()} -> {prices.index[-1].date()}")

st.title(f"📈 {ticker} - research dashboard")
st.caption("Educational research tool. Not financial advice. Past performance does not predict future results.")

tabs = st.tabs(["Overview", "Forecast", "Model performance", "Backtest", "Risk", "Research signal"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    p = prices[ticker]
    r = daily_returns(p).dropna()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last close", f"${p.iloc[-1]:,.2f}")
    c2.metric("1-day return", f"{r.iloc[-1]:+.2%}")
    c3.metric("1-year return", f"{p.iloc[-1] / p.iloc[-253] - 1:+.1%}")
    c4.metric("21d ann. volatility", f"{r.tail(21).std() * np.sqrt(252):.1%}")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.5, .25, .25],
                        subplot_titles=("Adjusted close", "Daily return", "Rolling volatility (annualised)"))
    fig.add_scatter(x=p.index, y=p, name="Close", row=1, col=1)
    fig.add_scatter(x=p.index, y=p.rolling(50).mean(), name="SMA 50", row=1, col=1)
    fig.add_scatter(x=p.index, y=p.rolling(200).mean(), name="SMA 200", row=1, col=1)
    fig.add_scatter(x=r.index, y=r, name="Return", line=dict(width=.7), row=2, col=1)
    rv = rolling_volatility(r, (21, 63))
    for c in rv:
        fig.add_scatter(x=rv.index, y=rv[c], name=c, row=3, col=1)
    fig.update_layout(height=720, hovermode="x unified", legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Correlation of daily returns**")
    corr = daily_returns(prices).dropna().corr()
    st.plotly_chart(go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                                         colorscale="RdBu_r", text=corr.round(2).values,
                                         texttemplate="%{text}")).update_layout(height=420),
                    use_container_width=True)

# ------------------------------------------------------------------ forecast
with tabs[1]:
    st.subheader("Next-trading-day forecast")
    st.caption(f"Predicted return for {R['next_date'].date()} (models refit on all history).")
    nd = pd.Series(R["next_day"]).rename("Predicted next-day return").to_frame()
    nd["Implied price"] = prices[ticker].iloc[-1] * (1 + nd.iloc[:, 0])
    st.dataframe(nd.style.format({"Predicted next-day return": "{:+.3%}", "Implied price": "${:,.2f}"}))
    st.subheader("Out-of-sample: predicted vs actual returns (test period)")
    models = st.multiselect("Models", list(R["preds"].columns), default=["Ridge", "Random Forest"])
    n = st.slider("Show last N test days", 30, len(R["test"]), min(120, len(R["test"])))
    fig = go.Figure()
    fig.add_scatter(x=R["test"].index[-n:], y=R["test"]["target"].iloc[-n:], name="Actual", line=dict(color="black", width=1))
    for m in models:
        fig.add_scatter(x=R["preds"].index[-n:], y=R["preds"][m].iloc[-n:], name=m)
    fig.update_layout(height=420, yaxis_tickformat=".1%", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.info("Daily returns are very noisy; predicted returns are tiny compared with actual moves. "
            "That is expected, and why every model is compared with the zero-return baseline.")

# ------------------------------------------------------------------ models
with tabs[2]:
    m = R["metrics"].drop(columns=["Ticker", "N test"])
    st.write(f"Train: up to **{R['train_end'].date()}** | Test (unseen): from **{R['test_start'].date()}** "
             f"({len(R['test'])} days)" + (f" | ARIMA order {R['arima_order']}" if R["arima_order"] else ""))
    st.dataframe(m.style.format({"MAE": "{:.5f}", "RMSE": "{:.5f}", "Directional acc.": "{:.1%}",
                                 "Price MAE ($)": "{:.2f}", "Price RMSE ($)": "{:.2f}",
                                 "RMSE gain vs baseline (%)": "{:+.2f}", "MAE gain vs baseline (%)": "{:+.2f}",
                                 "DM p-value": "{:.3f}"}), use_container_width=True)
    best = res["best"].set_index("Ticker").loc[ticker]
    st.success(f"Best model for {ticker} by test RMSE: **{best['Model']}** - "
               + ("beats the baseline." if best["Beats baseline"] else "does NOT beat the zero-return baseline."))
    g = res["gb_decision"]
    st.caption(f"Gradient Boosting {'kept' if g['kept'] else 'dropped'}: it beat Random Forest RMSE by "
               f">= {CFG.gb_min_improvement:.0%} on {g['wins']}/{g['n']} stocks.")
    with st.expander("All stocks / all models"):
        st.dataframe(res["comparison"], use_container_width=True)
    st.markdown("**Random Forest feature importance**")
    st.bar_chart(R["importance"].head(10))

# ------------------------------------------------------------------ backtest
with tabs[3]:
    st.caption(f"Unseen test period only. Costs: {CFG.commission_bps:.0f} bp commission + {CFG.slippage_bps:.0f} bp "
               "slippage per unit of turnover. Signal: Buy if predicted return > 0, else Hold cash.")
    fig = go.Figure()
    for name, bt in R["curves"].items():
        fig.add_scatter(x=bt.index, y=bt["equity"], name=name,
                        line=dict(width=3 if name == "Buy & hold" else 1.5, dash="dot" if name == "Buy & hold" else "solid"))
    fig.update_layout(height=420, yaxis_title="Growth of 1.0", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(R["bt_stats"].style.format({"Total return": "{:+.1%}", "CAGR": "{:+.1%}", "Ann. volatility": "{:.1%}",
                                              "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}", "Exposure": "{:.0%}",
                                              "Total costs": "{:.2%}"}), use_container_width=True)
    st.markdown("**Portfolio (equal-weight, best model per stock) vs buy & hold**")
    pc = (1 + res["portfolio_curves"]).cumprod()
    st.line_chart(pc)

# ------------------------------------------------------------------ risk
with tabs[4]:
    which = st.radio("Period", ["Full history", "Test period"], horizontal=True)
    rt = res["risk_full"] if which == "Full history" else res["risk_test"]
    st.dataframe(rt.style.format("{:.2%}", subset=[c for c in rt.columns if c != "Sharpe"])
                 .format("{:.2f}", subset=["Sharpe"])
                 .apply(lambda s: ["background-color:#fff3cd" if i in (ticker, "Portfolio (EW)") else "" for i in s.index], axis=0),
                 use_container_width=True)
    st.caption("VaR / CVaR are 1-day historical losses (positive = loss). Sharpe uses a risk-free rate of "
               f"{CFG.risk_free_annual:.1%}. Portfolio = equal weights, rebalanced daily.")
    rr = res["returns"][ticker]
    dd = drawdown_series(rr)
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown"))
    fig.update_layout(height=300, yaxis_tickformat=".0%", title=f"{ticker} drawdown")
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ signal
with tabs[5]:
    sig = res["signals"][ticker]
    colour = {"BUY": "green", "NEUTRAL": "orange", "AVOID": "red"}[sig["label"]]
    st.markdown(f"## Research signal: :{colour}[{sig['label']}]  (score {sig['score']:+d})")
    st.dataframe(pd.DataFrame(sig["components"], columns=["Rule", "Score", "Reason"]), hide_index=True,
                 use_container_width=True)
    st.markdown(f"**Rules:** score >= {CFG.buy_score:+d} -> BUY; <= {CFG.avoid_score:+d} -> AVOID; otherwise NEUTRAL. "
                "The model-forecast rule only counts when the best model beats the zero-return baseline "
                f"(lower MAE and RMSE and Diebold-Mariano p < {CFG.signal_dm_alpha}). On real data this will "
                "often not be the case - the signal then rests on trend, drawdown and volatility alone.")
    st.warning("This is a transparent, rules-based research aid, not investment advice.")
