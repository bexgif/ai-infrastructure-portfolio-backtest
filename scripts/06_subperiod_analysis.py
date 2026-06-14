# scripts/06_subperiod_analysis.py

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
RISK_FREE_RATE = 0.00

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
# 4. Define subperiods
# --------------------------------------------------

subperiods = {
    "Full sample, 2019 onwards": "2019-01-03",
    "COVID-era onwards, 2020 onwards": "2020-01-01",
    "AI-boom period, post-ChatGPT": "2022-12-01",
    "Recent period, 2024 onwards": "2024-01-01",
}


# --------------------------------------------------
# 5. Run subperiod analysis
# --------------------------------------------------

all_results = []

for period_name, start_date in subperiods.items():
    period_returns = returns.loc[returns.index >= start_date].copy()

    print(f"\nAnalysing: {period_name}")
    print(f"Start: {period_returns.index.min().date()}")
    print(f"End:   {period_returns.index.max().date()}")
    print(f"Observations: {period_returns.shape[0]}")

    for portfolio in period_returns.columns:
        r = period_returns[portfolio].dropna()

        cumulative_wealth = (1 + r).prod()

        row = {
            "period": period_name,
            "start_date": r.index.min().date(),
            "end_date": r.index.max().date(),
            "portfolio": portfolio,
            "observations": r.shape[0],
            "cumulative_wealth": cumulative_wealth,
            "total_return": cumulative_wealth - 1,
            "annualised_return": annualised_return(r),
            "annualised_volatility": annualised_volatility(r),
            "sharpe_ratio_rf_0": sharpe_ratio(r),
            "max_drawdown": max_drawdown(r),
            "correlation_with_QQQ": r.corr(period_returns["QQQ"]),
            "beta_to_QQQ": beta_to_benchmark(r, period_returns["QQQ"]),
            "tracking_error_vs_QQQ": tracking_error(r, period_returns["QQQ"]),
            "information_ratio_vs_QQQ": information_ratio(r, period_returns["QQQ"]),
        }

        all_results.append(row)


subperiod_summary = pd.DataFrame(all_results)

subperiod_summary = subperiod_summary.sort_values(
    by=["period", "annualised_return"],
    ascending=[True, False]
)


# --------------------------------------------------
# 6. Create compact ranking table
# --------------------------------------------------

ranking_table = subperiod_summary.copy()

ranking_table["rank_by_annualised_return"] = (
    ranking_table
    .groupby("period")["annualised_return"]
    .rank(ascending=False, method="min")
)

ranking_table["rank_by_sharpe"] = (
    ranking_table
    .groupby("period")["sharpe_ratio_rf_0"]
    .rank(ascending=False, method="min")
)

ranking_table = ranking_table[
    [
        "period",
        "portfolio",
        "rank_by_annualised_return",
        "rank_by_sharpe",
        "annualised_return",
        "annualised_volatility",
        "sharpe_ratio_rf_0",
        "max_drawdown",
        "correlation_with_QQQ",
        "beta_to_QQQ",
        "information_ratio_vs_QQQ",
    ]
]


# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

subperiod_summary_file = os.path.join(
    OUTPUTS_PATH,
    "subperiod_performance_summary.csv"
)

ranking_table_file = os.path.join(
    OUTPUTS_PATH,
    "subperiod_ranking_table.csv"
)

subperiod_summary.to_csv(subperiod_summary_file, index=False)
ranking_table.to_csv(ranking_table_file, index=False)

print(f"\nSaved subperiod performance summary to: {subperiod_summary_file}")
print(f"Saved subperiod ranking table to: {ranking_table_file}")


# --------------------------------------------------
# 8. Print key report-friendly outputs
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\nSubperiod ranking table:")
print(ranking_table)

print("\nSubperiod analysis complete.")