# scripts/09_prepare_report_tables.py

import os
import pandas as pd


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

OUTPUTS_PATH = "outputs"
REPORT_TABLES_PATH = os.path.join(OUTPUTS_PATH, "report_tables")

os.makedirs(REPORT_TABLES_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def pct(x):
    if pd.isna(x):
        return ""
    return f"{x * 100:.1f}%"

def num(x):
    if pd.isna(x):
        return ""
    return f"{x:.2f}"

def p_value(x):
    if pd.isna(x):
        return ""
    return f"{x:.3f}"


# --------------------------------------------------
# 3. Table 1: Main performance summary
# --------------------------------------------------

performance = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "performance_summary.csv")
)

main_performance = performance[
    [
        "portfolio",
        "cumulative_wealth",
        "annualised_return",
        "annualised_volatility",
        "sharpe_ratio_rf_0",
        "max_drawdown",
        "correlation_with_QQQ",
        "beta_to_QQQ",
        "information_ratio_vs_QQQ",
    ]
].copy()

main_performance = main_performance.rename(columns={
    "portfolio": "Portfolio",
    "cumulative_wealth": "Final wealth from $1",
    "annualised_return": "Annualised return",
    "annualised_volatility": "Annualised volatility",
    "sharpe_ratio_rf_0": "Sharpe ratio",
    "max_drawdown": "Maximum drawdown",
    "correlation_with_QQQ": "Correlation with QQQ",
    "beta_to_QQQ": "Beta to QQQ",
    "information_ratio_vs_QQQ": "Information ratio vs QQQ",
})

formatted_main_performance = main_performance.copy()

formatted_main_performance["Final wealth from $1"] = formatted_main_performance["Final wealth from $1"].map(num)
formatted_main_performance["Annualised return"] = formatted_main_performance["Annualised return"].map(pct)
formatted_main_performance["Annualised volatility"] = formatted_main_performance["Annualised volatility"].map(pct)
formatted_main_performance["Sharpe ratio"] = formatted_main_performance["Sharpe ratio"].map(num)
formatted_main_performance["Maximum drawdown"] = formatted_main_performance["Maximum drawdown"].map(pct)
formatted_main_performance["Correlation with QQQ"] = formatted_main_performance["Correlation with QQQ"].map(num)
formatted_main_performance["Beta to QQQ"] = formatted_main_performance["Beta to QQQ"].map(num)
formatted_main_performance["Information ratio vs QQQ"] = formatted_main_performance["Information ratio vs QQQ"].map(num)

formatted_main_performance.to_csv(
    os.path.join(REPORT_TABLES_PATH, "table_1_main_performance_summary.csv"),
    index=False
)


# --------------------------------------------------
# 4. Table 2: Subperiod ranking table
# --------------------------------------------------

subperiod = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "subperiod_ranking_table.csv")
)

subperiod_table = subperiod[
    [
        "period",
        "portfolio",
        "rank_by_annualised_return",
        "rank_by_sharpe",
        "annualised_return",
        "annualised_volatility",
        "sharpe_ratio_rf_0",
        "max_drawdown",
        "beta_to_QQQ",
    ]
].copy()

subperiod_table = subperiod_table.rename(columns={
    "period": "Period",
    "portfolio": "Portfolio",
    "rank_by_annualised_return": "Return rank",
    "rank_by_sharpe": "Sharpe rank",
    "annualised_return": "Annualised return",
    "annualised_volatility": "Annualised volatility",
    "sharpe_ratio_rf_0": "Sharpe ratio",
    "max_drawdown": "Maximum drawdown",
    "beta_to_QQQ": "Beta to QQQ",
})

formatted_subperiod = subperiod_table.copy()

formatted_subperiod["Return rank"] = formatted_subperiod["Return rank"].astype(int)
formatted_subperiod["Sharpe rank"] = formatted_subperiod["Sharpe rank"].astype(int)
formatted_subperiod["Annualised return"] = formatted_subperiod["Annualised return"].map(pct)
formatted_subperiod["Annualised volatility"] = formatted_subperiod["Annualised volatility"].map(pct)
formatted_subperiod["Sharpe ratio"] = formatted_subperiod["Sharpe ratio"].map(num)
formatted_subperiod["Maximum drawdown"] = formatted_subperiod["Maximum drawdown"].map(pct)
formatted_subperiod["Beta to QQQ"] = formatted_subperiod["Beta to QQQ"].map(num)

formatted_subperiod.to_csv(
    os.path.join(REPORT_TABLES_PATH, "table_2_subperiod_rankings.csv"),
    index=False
)


# --------------------------------------------------
# 5. Table 3: Robustness tests
# --------------------------------------------------

robustness = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "robustness_summary.csv")
)

robustness_focus = robustness[
    robustness["portfolio"].isin([
        "Original_Pure_AI_Tech",
        "Pure_AI_Tech_Ex_NVDA",
        "Original_AI_Infrastructure_Core",
        "AI_Infrastructure_No_Semis",
        "Original_Mixed_AI",
        "Mixed_AI_Ex_NVDA",
        "Mixed_AI_No_Semis",
        "QQQ",
        "SPY",
    ])
].copy()

robustness_table = robustness_focus[
    [
        "test_period",
        "portfolio",
        "cumulative_wealth",
        "annualised_return",
        "annualised_volatility",
        "sharpe_ratio_rf_0",
        "max_drawdown",
        "correlation_with_QQQ",
        "beta_to_QQQ",
        "information_ratio_vs_QQQ",
    ]
].copy()

robustness_table = robustness_table.rename(columns={
    "test_period": "Period",
    "portfolio": "Portfolio",
    "cumulative_wealth": "Final wealth from $1",
    "annualised_return": "Annualised return",
    "annualised_volatility": "Annualised volatility",
    "sharpe_ratio_rf_0": "Sharpe ratio",
    "max_drawdown": "Maximum drawdown",
    "correlation_with_QQQ": "Correlation with QQQ",
    "beta_to_QQQ": "Beta to QQQ",
    "information_ratio_vs_QQQ": "Information ratio vs QQQ",
})

formatted_robustness = robustness_table.copy()

formatted_robustness["Final wealth from $1"] = formatted_robustness["Final wealth from $1"].map(num)
formatted_robustness["Annualised return"] = formatted_robustness["Annualised return"].map(pct)
formatted_robustness["Annualised volatility"] = formatted_robustness["Annualised volatility"].map(pct)
formatted_robustness["Sharpe ratio"] = formatted_robustness["Sharpe ratio"].map(num)
formatted_robustness["Maximum drawdown"] = formatted_robustness["Maximum drawdown"].map(pct)
formatted_robustness["Correlation with QQQ"] = formatted_robustness["Correlation with QQQ"].map(num)
formatted_robustness["Beta to QQQ"] = formatted_robustness["Beta to QQQ"].map(num)
formatted_robustness["Information ratio vs QQQ"] = formatted_robustness["Information ratio vs QQQ"].map(num)

formatted_robustness.to_csv(
    os.path.join(REPORT_TABLES_PATH, "table_3_robustness_tests.csv"),
    index=False
)


# --------------------------------------------------
# 6. Table 4: Factor alpha summary
# --------------------------------------------------

alpha = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "factor_alpha_summary.csv")
)

# Keep the strongest model for the main report table
alpha_focus = alpha[
    alpha["model"] == "Fama_French_5_Factor_Plus_Momentum"
].copy()

alpha_table = alpha_focus[
    [
        "portfolio",
        "annualised_alpha",
        "alpha_t_stat",
        "alpha_p_value",
        "market_beta",
        "r_squared",
        "observations",
    ]
].copy()

alpha_table = alpha_table.rename(columns={
    "portfolio": "Portfolio",
    "annualised_alpha": "Annualised alpha",
    "alpha_t_stat": "Alpha t-stat",
    "alpha_p_value": "Alpha p-value",
    "market_beta": "Market beta",
    "r_squared": "R-squared",
    "observations": "Observations",
})

formatted_alpha = alpha_table.copy()

formatted_alpha["Annualised alpha"] = formatted_alpha["Annualised alpha"].map(pct)
formatted_alpha["Alpha t-stat"] = formatted_alpha["Alpha t-stat"].map(num)
formatted_alpha["Alpha p-value"] = formatted_alpha["Alpha p-value"].map(p_value)
formatted_alpha["Market beta"] = formatted_alpha["Market beta"].map(num)
formatted_alpha["R-squared"] = formatted_alpha["R-squared"].map(num)

formatted_alpha.to_csv(
    os.path.join(REPORT_TABLES_PATH, "table_4_factor_alpha_summary.csv"),
    index=False
)


# --------------------------------------------------
# 7. Save all tables into one Excel workbook
# --------------------------------------------------

excel_file = os.path.join(
    REPORT_TABLES_PATH,
    "report_tables.xlsx"
)

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    formatted_main_performance.to_excel(writer, sheet_name="Main performance", index=False)
    formatted_subperiod.to_excel(writer, sheet_name="Subperiod rankings", index=False)
    formatted_robustness.to_excel(writer, sheet_name="Robustness tests", index=False)
    formatted_alpha.to_excel(writer, sheet_name="Factor alpha", index=False)


# --------------------------------------------------
# 8. Print confirmation
# --------------------------------------------------

print("Saved report-ready tables to:")
print(REPORT_TABLES_PATH)

print("\nFiles created:")
print("table_1_main_performance_summary.csv")
print("table_2_subperiod_rankings.csv")
print("table_3_robustness_tests.csv")
print("table_4_factor_alpha_summary.csv")
print("report_tables.xlsx")

print("\nMain performance table preview:")
print(formatted_main_performance)

print("\nFactor alpha table preview:")
print(formatted_alpha)

print("\nReport table preparation complete.")