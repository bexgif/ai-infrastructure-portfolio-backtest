# scripts/07_robustness_tests.py

import os
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

PROCESSED_DATA_PATH = "data/processed"
OUTPUTS_PATH = "outputs"

RETURNS_FILE = os.path.join(
    PROCESSED_DATA_PATH,
    "daily_returns_main_sample.csv"
)

TRADING_DAYS = 252
RISK_FREE_RATE = 0.00

os.makedirs(OUTPUTS_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Load stock-level daily returns
# --------------------------------------------------

print("Loading stock-level daily returns...")

returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

returns = returns.sort_index()

print(f"Loaded returns with {returns.shape[0]} rows and {returns.shape[1]} tickers.")


# --------------------------------------------------
# 3. Portfolio helper function
# --------------------------------------------------

def monthly_rebalanced_portfolio(asset_returns: pd.DataFrame) -> pd.Series:
    """
    Equal-weighted portfolio rebalanced on the first available trading day
    of each calendar month.
    """

    asset_returns = asset_returns.dropna(how="any").copy()

    n_assets = asset_returns.shape[1]
    target_weights = pd.Series(1 / n_assets, index=asset_returns.columns)

    current_weights = target_weights.copy()
    portfolio_returns = []

    previous_month = None

    for date, row in asset_returns.iterrows():
        current_month = date.to_period("M")

        if previous_month is None or current_month != previous_month:
            current_weights = target_weights.copy()

        daily_portfolio_return = float((current_weights * row).sum())
        portfolio_returns.append(daily_portfolio_return)

        if 1 + daily_portfolio_return != 0:
            current_weights = current_weights * (1 + row) / (1 + daily_portfolio_return)

        previous_month = current_month

    return pd.Series(
        portfolio_returns,
        index=asset_returns.index,
        name="portfolio_return"
    )


# --------------------------------------------------
# 4. Performance helper functions
# --------------------------------------------------

def annualised_return(return_series: pd.Series) -> float:
    return_series = return_series.dropna()
    cumulative_growth = (1 + return_series).prod()
    n_days = return_series.shape[0]

    if n_days == 0:
        return np.nan

    return cumulative_growth ** (TRADING_DAYS / n_days) - 1


def annualised_volatility(return_series: pd.Series) -> float:
    return return_series.dropna().std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(return_series: pd.Series, risk_free_rate: float = RISK_FREE_RATE) -> float:
    ann_return = annualised_return(return_series)
    ann_vol = annualised_volatility(return_series)

    if ann_vol == 0:
        return np.nan

    return (ann_return - risk_free_rate) / ann_vol


def max_drawdown(return_series: pd.Series) -> float:
    cumulative = (1 + return_series.dropna()).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return drawdown.min()


def beta_to_benchmark(return_series: pd.Series, benchmark_series: pd.Series) -> float:
    aligned = pd.concat([return_series, benchmark_series], axis=1).dropna()
    aligned.columns = ["portfolio", "benchmark"]

    if aligned.empty:
        return np.nan

    benchmark_variance = aligned["benchmark"].var()

    if benchmark_variance == 0:
        return np.nan

    return aligned["portfolio"].cov(aligned["benchmark"]) / benchmark_variance


def tracking_error(return_series: pd.Series, benchmark_series: pd.Series) -> float:
    active_returns = (return_series - benchmark_series).dropna()
    return active_returns.std() * np.sqrt(TRADING_DAYS)


def information_ratio(return_series: pd.Series, benchmark_series: pd.Series) -> float:
    active_returns = (return_series - benchmark_series).dropna()

    if active_returns.empty:
        return np.nan

    active_return_annualised = active_returns.mean() * TRADING_DAYS
    te = tracking_error(return_series, benchmark_series)

    if te == 0:
        return np.nan

    return active_return_annualised / te


# --------------------------------------------------
# 5. Define robustness portfolios
# --------------------------------------------------

portfolio_definitions = {
    # Original benchmark portfolios
    "SPY": ["SPY"],
    "QQQ": ["QQQ"],

    # Original main portfolios, rebuilt here for comparison
    "Original_Pure_AI_Tech": [
        "NVDA", "MSFT", "GOOGL", "META", "AMD"
    ],

    "Original_AI_Infrastructure_Core": [
        "AVGO", "TSM",
        "EQIX", "DLR",
        "SBGSY", "ETN", "SIEGY",
        "VRT", "JCI",
        "FCX", "SCCO", "RIO", "BHP",
        "NEE", "VST"
    ],

    "Original_Mixed_AI": None,

    # Test 1: remove Nvidia from the pure AI tech portfolio
    "Pure_AI_Tech_Ex_NVDA": [
        "MSFT", "GOOGL", "META", "AMD"
    ],

    # Test 2: infrastructure with semis, but no Nvidia
    "AI_Infrastructure_With_Semis_Ex_NVDA": [
        "AMD", "AVGO", "TSM",
        "EQIX", "DLR",
        "SBGSY", "ETN", "SIEGY",
        "VRT", "JCI",
        "FCX", "SCCO", "RIO", "BHP",
        "NEE", "VST"
    ],

    # Test 3: physical infrastructure excluding all semiconductor names
    "AI_Infrastructure_No_Semis": [
        "EQIX", "DLR",
        "SBGSY", "ETN", "SIEGY",
        "VRT", "JCI",
        "FCX", "SCCO", "RIO", "BHP",
        "NEE", "VST"
    ],
}


# --------------------------------------------------
# 6. Build portfolio returns
# --------------------------------------------------

portfolio_returns = pd.DataFrame(index=returns.index)

for portfolio_name, tickers in portfolio_definitions.items():
    if tickers is None:
        continue

    selected_returns = returns[tickers].copy()

    if len(tickers) == 1:
        portfolio_returns[portfolio_name] = selected_returns.iloc[:, 0]
    else:
        portfolio_returns[portfolio_name] = monthly_rebalanced_portfolio(selected_returns)


# Original mixed portfolio
portfolio_returns["Original_Mixed_AI"] = (
    0.5 * portfolio_returns["Original_Pure_AI_Tech"]
    + 0.5 * portfolio_returns["Original_AI_Infrastructure_Core"]
)

# No-Nvidia mixed portfolio
portfolio_returns["Mixed_AI_Ex_NVDA"] = (
    0.5 * portfolio_returns["Pure_AI_Tech_Ex_NVDA"]
    + 0.5 * portfolio_returns["Original_AI_Infrastructure_Core"]
)

# No-semiconductor mixed portfolio
portfolio_returns["Mixed_AI_No_Semis"] = (
    0.5 * portfolio_returns["Pure_AI_Tech_Ex_NVDA"]
    + 0.5 * portfolio_returns["AI_Infrastructure_No_Semis"]
)


# Reorder columns
portfolio_returns = portfolio_returns[
    [
        "Original_Pure_AI_Tech",
        "Pure_AI_Tech_Ex_NVDA",
        "Original_AI_Infrastructure_Core",
        "AI_Infrastructure_With_Semis_Ex_NVDA",
        "AI_Infrastructure_No_Semis",
        "Original_Mixed_AI",
        "Mixed_AI_Ex_NVDA",
        "Mixed_AI_No_Semis",
        "QQQ",
        "SPY",
    ]
]


# --------------------------------------------------
# 7. Calculate full-sample robustness metrics
# --------------------------------------------------

summary_rows = []

for portfolio in portfolio_returns.columns:
    r = portfolio_returns[portfolio].dropna()

    cumulative_wealth = (1 + r).prod()

    row = {
        "test_period": "Full sample, 2019 onwards",
        "portfolio": portfolio,
        "start_date": r.index.min().date(),
        "end_date": r.index.max().date(),
        "observations": r.shape[0],
        "cumulative_wealth": cumulative_wealth,
        "total_return": cumulative_wealth - 1,
        "annualised_return": annualised_return(r),
        "annualised_volatility": annualised_volatility(r),
        "sharpe_ratio_rf_0": sharpe_ratio(r),
        "max_drawdown": max_drawdown(r),
        "correlation_with_QQQ": r.corr(portfolio_returns["QQQ"]),
        "beta_to_QQQ": beta_to_benchmark(r, portfolio_returns["QQQ"]),
        "information_ratio_vs_QQQ": information_ratio(r, portfolio_returns["QQQ"]),
    }

    summary_rows.append(row)


# --------------------------------------------------
# 8. AI-boom robustness metrics
# --------------------------------------------------

ai_boom_returns = portfolio_returns.loc[
    portfolio_returns.index >= "2022-12-01"
].copy()

for portfolio in ai_boom_returns.columns:
    r = ai_boom_returns[portfolio].dropna()

    cumulative_wealth = (1 + r).prod()

    row = {
        "test_period": "AI-boom period, post-ChatGPT",
        "portfolio": portfolio,
        "start_date": r.index.min().date(),
        "end_date": r.index.max().date(),
        "observations": r.shape[0],
        "cumulative_wealth": cumulative_wealth,
        "total_return": cumulative_wealth - 1,
        "annualised_return": annualised_return(r),
        "annualised_volatility": annualised_volatility(r),
        "sharpe_ratio_rf_0": sharpe_ratio(r),
        "max_drawdown": max_drawdown(r),
        "correlation_with_QQQ": r.corr(ai_boom_returns["QQQ"]),
        "beta_to_QQQ": beta_to_benchmark(r, ai_boom_returns["QQQ"]),
        "information_ratio_vs_QQQ": information_ratio(r, ai_boom_returns["QQQ"]),
    }

    summary_rows.append(row)


robustness_summary = pd.DataFrame(summary_rows)

robustness_summary = robustness_summary.sort_values(
    by=["test_period", "annualised_return"],
    ascending=[True, False]
)


# --------------------------------------------------
# 9. Save outputs
# --------------------------------------------------

portfolio_returns_file = os.path.join(
    PROCESSED_DATA_PATH,
    "robustness_portfolio_daily_returns.csv"
)

robustness_summary_file = os.path.join(
    OUTPUTS_PATH,
    "robustness_summary.csv"
)

portfolio_returns.to_csv(portfolio_returns_file)
robustness_summary.to_csv(robustness_summary_file, index=False)

print(f"Saved robustness portfolio returns to: {portfolio_returns_file}")
print(f"Saved robustness summary to: {robustness_summary_file}")


# --------------------------------------------------
# 10. Print results
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

print("\nRobustness summary:")
print(robustness_summary)

print("\nRobustness tests complete.")