# scripts/03_build_portfolios.py

import os
import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

PROCESSED_DATA_PATH = "data/processed"
OUTPUTS_PATH = "outputs"

RETURNS_FILE = os.path.join(PROCESSED_DATA_PATH, "daily_returns_main_sample.csv")

os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
os.makedirs(OUTPUTS_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Load daily returns
# --------------------------------------------------

print("Loading daily returns...")

returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

returns = returns.sort_index()

print(f"Loaded daily returns with {returns.shape[0]} rows and {returns.shape[1]} tickers.")


# --------------------------------------------------
# 3. Define portfolio constituents
# --------------------------------------------------

portfolio_definitions = {
    "Pure_AI_Tech": [
        "NVDA", "MSFT", "GOOGL", "META", "AMD"
    ],

    # Main academic infrastructure portfolio.
    # Excludes NVDA and AMD to avoid too much overlap with Pure_AI_Tech.
    "AI_Infrastructure_Core": [
        "AVGO", "TSM",
        "EQIX", "DLR",
        "SBGSY", "ETN", "SIEGY",
        "VRT", "JCI",
        "FCX", "SCCO", "RIO", "BHP",
        "NEE", "VST"
    ],

    # Robustness version that treats NVDA and AMD as part of AI infrastructure.
    "AI_Infrastructure_With_Semis": [
        "NVDA", "AMD", "AVGO", "TSM",
        "EQIX", "DLR",
        "SBGSY", "ETN", "SIEGY",
        "VRT", "JCI",
        "FCX", "SCCO", "RIO", "BHP",
        "NEE", "VST"
    ],

    "SPY": ["SPY"],
    "QQQ": ["QQQ"],
}


# --------------------------------------------------
# 4. Check all required tickers exist
# --------------------------------------------------

all_required_tickers = sorted(
    set(ticker for tickers in portfolio_definitions.values() for ticker in tickers)
)

missing_tickers = [ticker for ticker in all_required_tickers if ticker not in returns.columns]

if missing_tickers:
    raise ValueError(f"Missing tickers in returns file: {missing_tickers}")

print("All portfolio tickers found in return data.")


# --------------------------------------------------
# 5. Monthly rebalanced portfolio function
# --------------------------------------------------

def monthly_rebalanced_portfolio(asset_returns: pd.DataFrame) -> pd.Series:
    """
    Builds an equal-weighted portfolio that is rebalanced at the start
    of each calendar month.

    The portfolio return each day is calculated using the weights that
    were in place at the start of that day. After returns are realised,
    weights are allowed to drift until the next monthly rebalance.
    """

    asset_returns = asset_returns.dropna(how="any").copy()

    n_assets = asset_returns.shape[1]
    target_weights = pd.Series(
        1 / n_assets,
        index=asset_returns.columns
    )

    current_weights = target_weights.copy()
    portfolio_returns = []

    previous_month = None

    for date, row in asset_returns.iterrows():
        current_month = date.to_period("M")

        # Rebalance on the first available trading day of each month
        if previous_month is None or current_month != previous_month:
            current_weights = target_weights.copy()

        # Portfolio return for the day
        daily_portfolio_return = float((current_weights * row).sum())
        portfolio_returns.append(daily_portfolio_return)

        # Update weights after daily returns
        if 1 + daily_portfolio_return != 0:
            current_weights = current_weights * (1 + row) / (1 + daily_portfolio_return)

        previous_month = current_month

    return pd.Series(
        portfolio_returns,
        index=asset_returns.index,
        name="portfolio_return"
    )


# --------------------------------------------------
# 6. Build portfolio daily returns
# --------------------------------------------------

portfolio_returns = pd.DataFrame(index=returns.index)

for portfolio_name, tickers in portfolio_definitions.items():
    selected_returns = returns[tickers].copy()

    if len(tickers) == 1:
        portfolio_returns[portfolio_name] = selected_returns.iloc[:, 0]
    else:
        portfolio_returns[portfolio_name] = monthly_rebalanced_portfolio(selected_returns)

print("Built monthly rebalanced portfolio returns.")


# --------------------------------------------------
# 7. Build 50/50 mixed AI portfolio
# --------------------------------------------------

portfolio_returns["Mixed_AI"] = (
    0.5 * portfolio_returns["Pure_AI_Tech"]
    + 0.5 * portfolio_returns["AI_Infrastructure_Core"]
)


# Reorder columns
portfolio_returns = portfolio_returns[
    [
        "Pure_AI_Tech",
        "AI_Infrastructure_Core",
        "AI_Infrastructure_With_Semis",
        "Mixed_AI",
        "SPY",
        "QQQ",
    ]
]


# --------------------------------------------------
# 8. Calculate cumulative returns
# --------------------------------------------------

cumulative_returns = (1 + portfolio_returns).cumprod()

# Start cumulative wealth at 1.0
cumulative_returns = cumulative_returns.rename_axis("Date")


# --------------------------------------------------
# 9. Calculate monthly portfolio returns
# --------------------------------------------------

monthly_portfolio_returns = (
    (1 + portfolio_returns)
    .resample("ME")
    .prod()
    - 1
)


# --------------------------------------------------
# 10. Save outputs
# --------------------------------------------------

daily_portfolio_returns_file = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_daily_returns.csv"
)

cumulative_returns_file = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_cumulative_returns.csv"
)

monthly_portfolio_returns_file = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_monthly_returns.csv"
)

portfolio_returns.to_csv(daily_portfolio_returns_file)
cumulative_returns.to_csv(cumulative_returns_file)
monthly_portfolio_returns.to_csv(monthly_portfolio_returns_file)

print(f"Saved daily portfolio returns to: {daily_portfolio_returns_file}")
print(f"Saved cumulative returns to: {cumulative_returns_file}")
print(f"Saved monthly portfolio returns to: {monthly_portfolio_returns_file}")


# --------------------------------------------------
# 11. Save portfolio constituent table
# --------------------------------------------------

constituent_rows = []

for portfolio_name, tickers in portfolio_definitions.items():
    for ticker in tickers:
        constituent_rows.append({
            "portfolio": portfolio_name,
            "ticker": ticker
        })

constituents = pd.DataFrame(constituent_rows)

constituents_file = os.path.join(
    OUTPUTS_PATH,
    "portfolio_constituents.csv"
)

constituents.to_csv(constituents_file, index=False)

print(f"Saved portfolio constituents to: {constituents_file}")


# --------------------------------------------------
# 12. Print preview
# --------------------------------------------------

print("\nPortfolio daily returns preview:")
print(portfolio_returns.tail())

print("\nCumulative return preview:")
print(cumulative_returns.tail())

print("\nFinal cumulative wealth:")
print(cumulative_returns.iloc[-1].sort_values(ascending=False))

print("\nPortfolio construction complete.")