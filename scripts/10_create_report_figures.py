# scripts/10_create_report_figures.py

import os
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

OUTPUTS_PATH = "outputs"
FIGURES_PATH = "figures"

os.makedirs(FIGURES_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Load raw output tables
# --------------------------------------------------

performance = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "performance_summary.csv")
)

subperiod = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "subperiod_ranking_table.csv")
)

robustness = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "robustness_summary.csv")
)

alpha = pd.read_csv(
    os.path.join(OUTPUTS_PATH, "factor_alpha_summary.csv")
)


# --------------------------------------------------
# 3. Helper function
# --------------------------------------------------

def clean_name(name):
    return (
        name
        .replace("AI_Infrastructure_With_Semis", "Infrastructure + Semis")
        .replace("AI_Infrastructure_Core", "Infrastructure Core")
        .replace("Pure_AI_Tech", "Pure AI Tech")
        .replace("Mixed_AI", "Mixed AI")
        .replace("Original_", "")
        .replace("_Ex_NVDA", " ex-Nvidia")
        .replace("_No_Semis", " no semis")
        .replace("_", " ")
    )


# --------------------------------------------------
# 4. Figure 8: Annualised return comparison
# --------------------------------------------------

main = performance.copy()
main["display_name"] = main["portfolio"].map(clean_name)
main = main.sort_values("annualised_return", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(main["display_name"], main["annualised_return"] * 100)
plt.title("Annualised Return by Portfolio")
plt.xlabel("Annualised return (%)")
plt.ylabel("Portfolio")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_8_annualised_returns.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 5. Figure 9: Risk-adjusted performance
# --------------------------------------------------

main = performance.copy()
main["display_name"] = main["portfolio"].map(clean_name)
main = main.sort_values("sharpe_ratio_rf_0", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(main["display_name"], main["sharpe_ratio_rf_0"])
plt.title("Risk-Adjusted Performance by Portfolio")
plt.xlabel("Sharpe ratio, risk-free rate = 0%")
plt.ylabel("Portfolio")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_9_sharpe_ratio_comparison.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 6. Figure 10: Factor-adjusted alpha
# --------------------------------------------------

alpha_focus = alpha[
    alpha["model"] == "Fama_French_5_Factor_Plus_Momentum"
].copy()

alpha_focus["display_name"] = alpha_focus["portfolio"].map(clean_name)
alpha_focus = alpha_focus.sort_values("annualised_alpha", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(alpha_focus["display_name"], alpha_focus["annualised_alpha"] * 100)
plt.title("Annualised Alpha: Fama-French 5-Factor plus Momentum Model")
plt.xlabel("Annualised alpha (%)")
plt.ylabel("Portfolio")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_10_factor_adjusted_alpha.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 7. Figure 11: AI-boom period annualised returns
# --------------------------------------------------

ai_boom = subperiod[
    subperiod["period"] == "AI-boom period, post-ChatGPT"
].copy()

ai_boom["display_name"] = ai_boom["portfolio"].map(clean_name)
ai_boom = ai_boom.sort_values("annualised_return", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(ai_boom["display_name"], ai_boom["annualised_return"] * 100)
plt.title("Annualised Returns During the AI-Boom Period")
plt.xlabel("Annualised return (%)")
plt.ylabel("Portfolio")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_11_ai_boom_returns.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 8. Figure 12: Robustness tests against QQQ
# --------------------------------------------------

robustness_focus = robustness[
    (robustness["test_period"] == "Full sample, 2019 onwards") &
    (robustness["portfolio"].isin([
        "Original_Pure_AI_Tech",
        "Pure_AI_Tech_Ex_NVDA",
        "Original_AI_Infrastructure_Core",
        "AI_Infrastructure_No_Semis",
        "Original_Mixed_AI",
        "Mixed_AI_Ex_NVDA",
        "Mixed_AI_No_Semis",
        "QQQ",
        "SPY",
    ]))
].copy()

robustness_focus["display_name"] = robustness_focus["portfolio"].map(clean_name)
robustness_focus = robustness_focus.sort_values("annualised_return", ascending=True)

plt.figure(figsize=(11, 7))
plt.barh(robustness_focus["display_name"], robustness_focus["annualised_return"] * 100)
plt.title("Robustness Tests: Annualised Returns, Full Sample")
plt.xlabel("Annualised return (%)")
plt.ylabel("Portfolio")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_12_robustness_annualised_returns.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


# --------------------------------------------------
# 9. Figure 13: Drawdown comparison from main table
# --------------------------------------------------

main = performance.copy()
main["display_name"] = main["portfolio"].map(clean_name)
main = main.sort_values("max_drawdown", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(main["display_name"], main["max_drawdown"] * 100)
plt.title("Maximum Drawdown by Portfolio")
plt.xlabel("Maximum drawdown (%)")
plt.ylabel("Portfolio")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

file_path = os.path.join(FIGURES_PATH, "figure_13_maximum_drawdowns.png")
plt.savefig(file_path, dpi=300)
plt.close()

print(f"Saved: {file_path}")


print("\nFinal report figures complete.")