"""Central configuration. Change values here, not inside the modules."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


@dataclass
class Config:
    tickers: list = field(default_factory=lambda: ["MSFT", "GOOG", "AAPL", "AMZN", "NVDA"])
    start_date: str = "2015-01-01"      # same window for every ticker
    end_date: str | None = None         # None = today
    test_fraction: float = 0.20         # last 20% of dates = unseen test set
    seed: int = 42
    trading_days: int = 252
    risk_free_annual: float = 0.0       # used in Sharpe; change to taste

    # feature windows (trading days)
    return_lags: int = 5
    roll_windows: tuple = (5, 10, 21)
    roll_return_windows: tuple = (5, 21, 63)

    # backtest
    commission_bps: float = 5.0         # per unit of turnover (one side)
    slippage_bps: float = 5.0           # per unit of turnover (one side)
    signal_threshold: float = 0.0       # go long if predicted return > threshold

    # gradient boosting is kept only if it beats RF by this relative RMSE margin
    gb_min_improvement: float = 0.01

    # research-signal rules (see stockml/signals.py)
    signal_return_threshold: float = 0.0003   # +/-3 bps predicted next-day return
    signal_dm_alpha: float = 0.10             # model must also be significantly better (DM test)
    buy_score: int = 2
    avoid_score: int = -2


CFG = Config()
