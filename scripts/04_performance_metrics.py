# scripts/04_performance_metrics.py

import os
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

PROCESSED_DATA_PATH = "data/processed"
OUTPUTS_PATH = "outputs"

PORTFOLIO_RETURNS_FILE = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_daily_returns.csv"
)

TRADING_DAYS = 252
RISK_FREE_RATE = 0.00  # Initial assumption. Later we can improve this using Fama-French RF.


os.makedirs(OUTPUTS_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Load portfolio returns
# --------------------------------------------------

print("Loading portfolio returns...")

returns = pd.read_csv(
    PORTFOLIO_RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

returns = returns.sort_index()

print(f"Loaded portfolio returns with {returns.shape[0]} rows and {returns.shape[1]} portfolios.")


# --------------------------------------------------
# 3. Helper functions
# --------------------------------------------------

def annualised_return(return_series: pd.Series) -> float:
    """
    Geometric annualised return.
    """
    return_series = return_series.dropna()
    cumulative_growth = (1 + return_series).prod()
    n_days = return_series.shape[0]
    return cumulative_growth ** (TRADING_DAYS / n_days) - 1


def annualised_volatility(return_series: pd.Series) -> float:
    """
    Annualised standard deviation of daily returns.
    """
    return return_series.dropna().std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(return_series: pd.Series, risk_free_rate: float = RISK_FREE_RATE) -> float:
    """
    Annualised Sharpe ratio.
    """
    ann_return = annualised_return(return_series)
    ann_vol = annualised_volatility(return_series)

    if ann_vol == 0:
        return np.nan

    return (ann_return - risk_free_rate) / ann_vol


def sortino_ratio(return_series: pd.Series, risk_free_rate: float = RISK_FREE_RATE) -> float:
    """
    Annualised Sortino ratio using downside deviation below zero.
    """
    return_series = return_series.dropna()
    ann_return = annualised_return(return_series)

    downside_returns = return_series[return_series < 0]

    if downside_returns.empty:
        return np.nan

    downside_deviation = downside_returns.std() * np.sqrt(TRADING_DAYS)

    if downside_deviation == 0:
        return np.nan

    return (ann_return - risk_free_rate) / downside_deviation


def max_drawdown(return_series: pd.Series) -> float:
    """
    Maximum drawdown from cumulative wealth.
    """
    cumulative = (1 + return_series.dropna()).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return drawdown.min()


def drawdown_series(return_series: pd.Series) -> pd.Series:
    """
    Full drawdown series.
    """
    cumulative = (1 + return_series.dropna()).cumprod()
    running_max = cumulative.cummax()
    return cumulative / running_max - 1


def beta_to_benchmark(return_series: pd.Series, benchmark_series: pd.Series) -> float:
    """
    Beta of a portfolio relative to a benchmark.
    """
    aligned = pd.concat([return_series, benchmark_series], axis=1).dropna()
    aligned.columns = ["portfolio", "benchmark"]

    covariance = aligned["portfolio"].cov(aligned["benchmark"])
    benchmark_variance = aligned["benchmark"].var()

    if benchmark_variance == 0:
        return np.nan

    return covariance / benchmark_variance


def tracking_error(return_series: pd.Series, benchmark_series: pd.Series) -> float:
    """
    Annualised tracking error relative to a benchmark.
    """
    active_returns = (return_series - benchmark_series).dropna()
    return active_returns.std() * np.sqrt(TRADING_DAYS)


def information_ratio(return_series: pd.Series, benchmark_series: pd.Series) -> float:
    """
    Information ratio relative to a benchmark.
    """
    active_returns = (return_series - benchmark_series).dropna()
    active_return_annualised = active_returns.mean() * TRADING_DAYS
    te = tracking_error(return_series, benchmark_series)

    if te == 0:
        return np.nan

    return active_return_annualised / te


# --------------------------------------------------
# 4. Calculate summary metrics
# --------------------------------------------------

summary_rows = []

for portfolio in returns.columns:
    r = returns[portfolio].dropna()

    cumulative_wealth = (1 + r).prod()
    total_return = cumulative_wealth - 1

    row = {
        "portfolio": portfolio,
        "start_date": r.index.min().date(),
        "end_date": r.index.max().date(),
        "observations": r.shape[0],
        "cumulative_wealth": cumulative_wealth,
        "total_return": total_return,
        "annualised_return": annualised_return(r),
        "annualised_volatility": annualised_volatility(r),
        "sharpe_ratio_rf_0": sharpe_ratio(r),
        "sortino_ratio_rf_0": sortino_ratio(r),
        "max_drawdown": max_drawdown(r),
        "calmar_ratio": annualised_return(r) / abs(max_drawdown(r)) if max_drawdown(r) != 0 else np.nan,
        "correlation_with_SPY": r.corr(returns["SPY"]),
        "correlation_with_QQQ": r.corr(returns["QQQ"]),
        "beta_to_SPY": beta_to_benchmark(r, returns["SPY"]),
        "beta_to_QQQ": beta_to_benchmark(r, returns["QQQ"]),
        "tracking_error_vs_QQQ": tracking_error(r, returns["QQQ"]),
        "information_ratio_vs_QQQ": information_ratio(r, returns["QQQ"]),
    }

    summary_rows.append(row)

performance_summary = pd.DataFrame(summary_rows)

performance_summary = performance_summary.sort_values(
    by="annualised_return",
    ascending=False
)


# --------------------------------------------------
# 5. Calculate correlation matrix
# --------------------------------------------------

correlation_matrix = returns.corr()


# --------------------------------------------------
# 6. Calculate drawdown table
# --------------------------------------------------

drawdowns = pd.DataFrame(index=returns.index)

for portfolio in returns.columns:
    drawdowns[portfolio] = drawdown_series(returns[portfolio])


# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

performance_summary_file = os.path.join(
    OUTPUTS_PATH,
    "performance_summary.csv"
)

correlation_matrix_file = os.path.join(
    OUTPUTS_PATH,
    "portfolio_correlation_matrix.csv"
)

drawdowns_file = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_drawdowns.csv"
)

performance_summary.to_csv(performance_summary_file, index=False)
correlation_matrix.to_csv(correlation_matrix_file)
drawdowns.to_csv(drawdowns_file)

print(f"Saved performance summary to: {performance_summary_file}")
print(f"Saved correlation matrix to: {correlation_matrix_file}")
print(f"Saved drawdowns to: {drawdowns_file}")


# --------------------------------------------------
# 8. Print key outputs
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

print("\nPerformance summary:")
print(performance_summary)

print("\nCorrelation matrix:")
print(correlation_matrix)

print("\nPerformance metrics complete.")