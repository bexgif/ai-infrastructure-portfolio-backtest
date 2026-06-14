# scripts/08_factor_regressions.py

import os
import re
import io
import zipfile
import urllib.request

import numpy as np
import pandas as pd
import statsmodels.api as sm


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

PROCESSED_DATA_PATH = "data/processed"
RAW_DATA_PATH = "data/raw"
OUTPUTS_PATH = "outputs"

PORTFOLIO_RETURNS_FILE = os.path.join(
    PROCESSED_DATA_PATH,
    "portfolio_daily_returns.csv"
)

TRADING_DAYS = 252

os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
os.makedirs(RAW_DATA_PATH, exist_ok=True)
os.makedirs(OUTPUTS_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Load portfolio returns
# --------------------------------------------------

print("Loading portfolio returns...")

portfolio_returns = pd.read_csv(
    PORTFOLIO_RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

portfolio_returns = portfolio_returns.sort_index()

start_date = portfolio_returns.index.min()
end_date = portfolio_returns.index.max()

print(f"Portfolio return sample:")
print(f"Start: {start_date.date()}")
print(f"End:   {end_date.date()}")
print(f"Rows:  {portfolio_returns.shape[0]}")


# --------------------------------------------------
# 3. Download and parse Kenneth French factor data
# --------------------------------------------------

def download_zip(url: str, output_path: str) -> str:
    print(f"Downloading: {url}")
    urllib.request.urlretrieve(url, output_path)
    print(f"Saved raw zip file to: {output_path}")
    return output_path


def parse_kenneth_french_daily_zip(zip_path: str, factor_columns: list) -> pd.DataFrame:
    """
    Parses Kenneth French daily CSV files from zipped format.

    The files contain explanatory header text, then rows beginning with YYYYMMDD.
    This function extracts only the numeric daily factor rows.
    """

    with zipfile.ZipFile(zip_path, "r") as z:
        file_name = z.namelist()[0]
        raw_text = z.read(file_name).decode("latin1")

    lines = raw_text.splitlines()

    data_lines = [
        line for line in lines
        if re.match(r"^\s*\d{8}\s*,", line)
    ]

    if not data_lines:
        raise ValueError(f"No daily factor data rows found in {zip_path}")

    csv_text = "\n".join(data_lines)

    df = pd.read_csv(
        io.StringIO(csv_text),
        header=None
    )

    expected_columns = ["Date"] + factor_columns

    if df.shape[1] != len(expected_columns):
        raise ValueError(
            f"Column mismatch in {zip_path}. "
            f"Expected {len(expected_columns)} columns but found {df.shape[1]}."
        )

    df.columns = expected_columns

    df["Date"] = pd.to_datetime(
        df["Date"].astype(str),
        format="%Y%m%d"
    )

    df = df.set_index("Date")

    for column in factor_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


ff5_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
mom_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"

ff5_zip_path = os.path.join(RAW_DATA_PATH, "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
mom_zip_path = os.path.join(RAW_DATA_PATH, "F-F_Momentum_Factor_daily_CSV.zip")

download_zip(ff5_url, ff5_zip_path)
download_zip(mom_url, mom_zip_path)

ff5 = parse_kenneth_french_daily_zip(
    ff5_zip_path,
    ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
)

momentum = parse_kenneth_french_daily_zip(
    mom_zip_path,
    ["Mom"]
)

factors = ff5.join(momentum, how="inner")

# Kenneth French factors are in percentages, so convert to decimals.
factors = factors / 100

# Keep the same date range as the portfolio returns.
factors = factors.loc[
    (factors.index >= start_date) &
    (factors.index <= end_date)
].copy()

factor_file = os.path.join(
    PROCESSED_DATA_PATH,
    "fama_french_daily_factors.csv"
)

factors.to_csv(factor_file)

print(f"\nSaved Fama-French factors to: {factor_file}")
print(f"Factor data rows: {factors.shape[0]}")
print("\nFactor preview:")
print(factors.head())


# --------------------------------------------------
# 4. Define regression helper
# --------------------------------------------------

def run_factor_regression(
    portfolio_name: str,
    model_name: str,
    factor_columns: list,
    portfolio_returns: pd.DataFrame,
    factors: pd.DataFrame
):
    """
    Runs this model:

    Portfolio excess return = alpha + factor loadings + error

    Uses Newey-West/HAC robust standard errors.
    """

    regression_data = pd.concat(
        [
            portfolio_returns[portfolio_name],
            factors[["RF"] + factor_columns]
        ],
        axis=1,
        join="inner"
    ).dropna()

    regression_data = regression_data.rename(
        columns={portfolio_name: "portfolio_return"}
    )

    y = regression_data["portfolio_return"] - regression_data["RF"]
    X = regression_data[factor_columns]
    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 5}
    )

    daily_alpha = model.params["const"]
    annualised_alpha = daily_alpha * TRADING_DAYS

    summary_row = {
        "portfolio": portfolio_name,
        "model": model_name,
        "start_date": regression_data.index.min().date(),
        "end_date": regression_data.index.max().date(),
        "observations": regression_data.shape[0],
        "daily_alpha": daily_alpha,
        "annualised_alpha": annualised_alpha,
        "alpha_t_stat": model.tvalues["const"],
        "alpha_p_value": model.pvalues["const"],
        "r_squared": model.rsquared,
    }

    summary_row["market_beta"] = (
        model.params["Mkt-RF"] if "Mkt-RF" in model.params.index else np.nan
    )

    coefficient_rows = []

    for variable in model.params.index:
        coefficient_rows.append({
            "portfolio": portfolio_name,
            "model": model_name,
            "variable": variable,
            "coefficient": model.params[variable],
            "t_stat": model.tvalues[variable],
            "p_value": model.pvalues[variable],
        })

    return summary_row, coefficient_rows


# --------------------------------------------------
# 5. Run regressions
# --------------------------------------------------

models = {
    "CAPM": ["Mkt-RF"],
    "Fama_French_3_Factor": ["Mkt-RF", "SMB", "HML"],
    "Fama_French_5_Factor": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
    "Fama_French_5_Factor_Plus_Momentum": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
}

portfolios_to_test = [
    "Pure_AI_Tech",
    "AI_Infrastructure_Core",
    "AI_Infrastructure_With_Semis",
    "Mixed_AI",
    "SPY",
    "QQQ",
]

summary_rows = []
coefficient_rows = []

for portfolio in portfolios_to_test:
    print(f"\nRunning regressions for: {portfolio}")

    for model_name, factor_columns in models.items():
        summary_row, coeffs = run_factor_regression(
            portfolio_name=portfolio,
            model_name=model_name,
            factor_columns=factor_columns,
            portfolio_returns=portfolio_returns,
            factors=factors
        )

        summary_rows.append(summary_row)
        coefficient_rows.extend(coeffs)


regression_summary = pd.DataFrame(summary_rows)
regression_coefficients = pd.DataFrame(coefficient_rows)


# --------------------------------------------------
# 6. Create report-friendly alpha summary
# --------------------------------------------------

alpha_summary = regression_summary[
    [
        "portfolio",
        "model",
        "annualised_alpha",
        "alpha_t_stat",
        "alpha_p_value",
        "market_beta",
        "r_squared",
        "observations",
    ]
].copy()

alpha_summary = alpha_summary.sort_values(
    by=["model", "annualised_alpha"],
    ascending=[True, False]
)


# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

regression_summary_file = os.path.join(
    OUTPUTS_PATH,
    "factor_regression_summary.csv"
)

regression_coefficients_file = os.path.join(
    OUTPUTS_PATH,
    "factor_regression_coefficients.csv"
)

alpha_summary_file = os.path.join(
    OUTPUTS_PATH,
    "factor_alpha_summary.csv"
)

regression_summary.to_csv(regression_summary_file, index=False)
regression_coefficients.to_csv(regression_coefficients_file, index=False)
alpha_summary.to_csv(alpha_summary_file, index=False)

print(f"\nSaved regression summary to: {regression_summary_file}")
print(f"Saved regression coefficients to: {regression_coefficients_file}")
print(f"Saved alpha summary to: {alpha_summary_file}")


# --------------------------------------------------
# 8. Print key output
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

print("\nAlpha summary:")
print(alpha_summary)

print("\nFactor regression analysis complete.")