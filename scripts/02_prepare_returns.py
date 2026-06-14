# scripts/02_prepare_returns.py

import os
import pandas as pd


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

RAW_DATA_PATH = "data/raw"
PROCESSED_DATA_PATH = "data/processed"

PRICE_FILE = os.path.join(RAW_DATA_PATH, "adjusted_close_prices.csv")

MAIN_SAMPLE_START = "2019-01-01"

os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)


# --------------------------------------------------
# 2. Load adjusted close prices
# --------------------------------------------------

print("Loading adjusted close prices...")

prices = pd.read_csv(
    PRICE_FILE,
    index_col=0,
    parse_dates=True
)

prices = prices.sort_index()

print(f"Loaded price data with {prices.shape[0]} rows and {prices.shape[1]} tickers.")


# --------------------------------------------------
# 3. Create full daily returns
# --------------------------------------------------

daily_returns_full = prices.pct_change(fill_method=None)

# Remove first row because returns are undefined on the first price date
daily_returns_full = daily_returns_full.dropna(how="all")

full_returns_file = os.path.join(PROCESSED_DATA_PATH, "daily_returns_full.csv")
daily_returns_full.to_csv(full_returns_file)

print(f"Saved full daily returns to: {full_returns_file}")


# --------------------------------------------------
# 4. Create main clean sample
# --------------------------------------------------

main_prices = prices.loc[prices.index >= MAIN_SAMPLE_START].copy()

# For the main academic sample, require all selected securities to have data.
main_prices = main_prices.dropna(axis=0, how="any")

main_daily_returns = main_prices.pct_change(fill_method=None).dropna(how="all")

main_prices_file = os.path.join(PROCESSED_DATA_PATH, "adjusted_close_prices_main_sample.csv")
main_returns_file = os.path.join(PROCESSED_DATA_PATH, "daily_returns_main_sample.csv")

main_prices.to_csv(main_prices_file)
main_daily_returns.to_csv(main_returns_file)

print(f"Saved main sample prices to: {main_prices_file}")
print(f"Saved main sample daily returns to: {main_returns_file}")


# --------------------------------------------------
# 5. Create monthly returns
# --------------------------------------------------

monthly_prices = main_prices.resample("ME").last()
monthly_returns = monthly_prices.pct_change(fill_method=None).dropna(how="all")

monthly_returns_file = os.path.join(PROCESSED_DATA_PATH, "monthly_returns_main_sample.csv")
monthly_returns.to_csv(monthly_returns_file)

print(f"Saved monthly returns to: {monthly_returns_file}")


# --------------------------------------------------
# 6. Data quality checks
# --------------------------------------------------

main_summary = pd.DataFrame({
    "first_valid_date": main_prices.apply(lambda x: x.first_valid_index()),
    "last_valid_date": main_prices.apply(lambda x: x.last_valid_index()),
    "missing_values_in_main_sample": main_prices.isna().sum(),
    "main_sample_observations": main_prices.count(),
})

main_summary.index.name = "ticker"

main_summary_file = os.path.join(PROCESSED_DATA_PATH, "main_sample_data_summary.csv")
main_summary.to_csv(main_summary_file)

print(f"Saved main sample summary to: {main_summary_file}")


# --------------------------------------------------
# 7. Print key outputs
# --------------------------------------------------

print("\nMain sample date range:")
print(f"Start: {main_prices.index.min().date()}")
print(f"End:   {main_prices.index.max().date()}")

print("\nMain sample data summary:")
print(main_summary)

print("\nDaily returns preview:")
print(main_daily_returns.tail())

print("\nMonthly returns preview:")
print(monthly_returns.tail())

print("\nReturn preparation complete.")