# scripts/05_create_charts.py

import os
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

PROCESSED_DATA_PATH = "data/processed"
OUTPUTS_PATH = "outputs"
FIGURES_PATH = "figures"

PORTFOLIO_RETURNS_FILE = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_daily_returns.csv"
)

CUMULATIVE_RETURNS_FILE = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_cumulative_returns.csv"
)

DRAWDOWNS_FILE = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_drawdowns.csv"
)

PERFORMANCE_SUMMARY_FILE = os.path.join(
    OUTPUTS_PATH,
    "performance_summary.csv"
)

os.makedirs(FIGURES_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading data for charts...")

returns = pd.read_csv(
    PORTFOLIO_RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

cumulative_returns = pd.read_csv(
    CUMULATIVE_RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

drawdowns = pd.read_csv(
    DRAWDOWNS_FILE,
    index_col=0,
    parse_dates=True
)

performance_summary = pd.read_csv(PERFORMANCE_SUMMARY_FILE)


# --------------------------------------------------
# 3. Chart 1: Cumulative wealth
# --------------------------------------------------

plt.figure(figsize=(12, 7))

for column in cumulative_returns.columns:
    plt.plot(cumulative_returns.index, cumulative_returns[column], label=column)

plt.title("Cumulative Wealth of AI Portfolios versus Benchmarks")
plt.xlabel("Date")
plt.ylabel("Growth of $1 Invested")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_1_cumulative_wealth.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 4. Chart 2: Cumulative wealth, log scale
# --------------------------------------------------

plt.figure(figsize=(12, 7))

for column in cumulative_returns.columns:
    plt.plot(cumulative_returns.index, cumulative_returns[column], label=column)

plt.title("Cumulative Wealth of AI Portfolios versus Benchmarks, Log Scale")
plt.xlabel("Date")
plt.ylabel("Growth of $1 Invested, Log Scale")
plt.yscale("log")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_2_cumulative_wealth_log_scale.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 5. Chart 3: Drawdowns
# --------------------------------------------------

plt.figure(figsize=(12, 7))

for column in drawdowns.columns:
    plt.plot(drawdowns.index, drawdowns[column], label=column)

plt.title("Portfolio Drawdowns")
plt.xlabel("Date")
plt.ylabel("Drawdown")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_3_drawdowns.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 6. Chart 4: Annualised return versus volatility
# --------------------------------------------------

plt.figure(figsize=(10, 7))

x = performance_summary["annualised_volatility"]
y = performance_summary["annualised_return"]

plt.scatter(x, y)

for _, row in performance_summary.iterrows():
    plt.annotate(
        row["portfolio"],
        (row["annualised_volatility"], row["annualised_return"]),
        textcoords="offset points",
        xytext=(6, 6),
        ha="left",
        fontsize=9
    )

plt.title("Annualised Return versus Annualised Volatility")
plt.xlabel("Annualised Volatility")
plt.ylabel("Annualised Return")
plt.grid(True, alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_4_return_vs_volatility.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 7. Chart 5: Sharpe ratio bar chart
# --------------------------------------------------

sharpe_data = performance_summary.sort_values(
    "sharpe_ratio_rf_0",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    sharpe_data["portfolio"],
    sharpe_data["sharpe_ratio_rf_0"]
)

plt.title("Sharpe Ratios by Portfolio")
plt.xlabel("Sharpe Ratio, Risk-Free Rate = 0%")
plt.ylabel("Portfolio")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_5_sharpe_ratios.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 8. Chart 6: Rolling 12-month returns
# --------------------------------------------------

rolling_12m_returns = (
    (1 + returns)
    .rolling(window=252)
    .apply(lambda x: x.prod() - 1, raw=False)
)

plt.figure(figsize=(12, 7))

for column in rolling_12m_returns.columns:
    plt.plot(rolling_12m_returns.index, rolling_12m_returns[column], label=column)

plt.title("Rolling 12-Month Returns")
plt.xlabel("Date")
plt.ylabel("Rolling 12-Month Return")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_6_rolling_12m_returns.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 9. Chart 7: Rolling correlation with QQQ
# --------------------------------------------------

rolling_corr_with_qqq = pd.DataFrame(index=returns.index)

for column in returns.columns:
    if column != "QQQ":
        rolling_corr_with_qqq[column] = (
            returns[column]
            .rolling(window=252)
            .corr(returns["QQQ"])
        )

plt.figure(figsize=(12, 7))

for column in rolling_corr_with_qqq.columns:
    plt.plot(rolling_corr_with_qqq.index, rolling_corr_with_qqq[column], label=column)

plt.title("Rolling 12-Month Correlation with QQQ")
plt.xlabel("Date")
plt.ylabel("Correlation with QQQ")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_7_rolling_correlation_with_qqq.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 10. Save rolling return and correlation data
# --------------------------------------------------

rolling_12m_returns_file = os.path.join(
    PROCESSED_DATA_PATH,
    "rolling_12m_returns.csv"
)

rolling_corr_file = os.path.join(
    PROCESSED_DATA_PATH,
    "rolling_12m_correlation_with_qqq.csv"
)

rolling_12m_returns.to_csv(rolling_12m_returns_file)
rolling_corr_with_qqq.to_csv(rolling_corr_file)

print(f"Saved rolling 12-month returns to: {rolling_12m_returns_file}")
print(f"Saved rolling correlations to: {rolling_corr_file}")


print("\nChart creation complete.")