# scripts/01_download_prices.py

import os
import pandas as pd
import yfinance as yf


START_DATE = "2018-01-01"
END_DATE = None 

RAW_DATA_PATH = "data/raw"
PROCESSED_DATA_PATH = "data/processed"

os.makedirs(RAW_DATA_PATH, exist_ok=True)
os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)


# 2. Define tickers

tickers = {
    # Pure AI tech portfolio
    "NVDA": "Nvidia",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "META": "Meta",
    "AMD": "AMD",

    # Semiconductors
    "AVGO": "Broadcom",
    "TSM": "TSMC",

    # Data centre REITs
    "EQIX": "Equinix",
    "DLR": "Digital Realty",

    # Power, grid, and electrical equipment
    "SBGSY": "Schneider Electric ADR",
    "ETN": "Eaton",
    "SIEGY": "Siemens ADR",

    # Cooling and building systems
    "VRT": "Vertiv",
    "JCI": "Johnson Controls",

    # Minerals and raw materials
    "FCX": "Freeport-McMoRan",
    "SCCO": "Southern Copper",
    "RIO": "Rio Tinto ADR",
    "BHP": "BHP ADR",

    # Utilities and power generation
    "NEE": "NextEra Energy",
    "VST": "Vistra",

    # Benchmarks
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq-100 ETF",
}


all_tickers = list(tickers.keys())


# --------------------------------------------------
# 3. Download adjusted price data
# --------------------------------------------------

print("Downloading price data...")

data = yf.download(
    tickers=all_tickers,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=True,
    group_by="column",
    threads=True,
)

# With auto_adjust=True, the Close column is adjusted for dividends and splits.
if isinstance(data.columns, pd.MultiIndex):
    prices = data["Close"].copy()
else:
    prices = data[["Close"]].copy()

prices = prices.sort_index()


# --------------------------------------------------
# 4. Save raw adjusted close prices
# --------------------------------------------------

raw_price_file = os.path.join(RAW_DATA_PATH, "adjusted_close_prices.csv")
prices.to_csv(raw_price_file)

print(f"Saved adjusted close prices to: {raw_price_file}")


# --------------------------------------------------
# 5. Basic data quality checks
# --------------------------------------------------

summary = pd.DataFrame({
    "company_name": pd.Series(tickers),
    "first_valid_date": prices.apply(lambda x: x.first_valid_index()),
    "last_valid_date": prices.apply(lambda x: x.last_valid_index()),
    "missing_values": prices.isna().sum(),
    "total_observations": prices.count(),
})

summary.index.name = "ticker"

summary_file = os.path.join(PROCESSED_DATA_PATH, "data_availability_summary.csv")
summary.to_csv(summary_file)

print(f"Saved data availability summary to: {summary_file}")


# --------------------------------------------------
# 6. Print summary to screen
# --------------------------------------------------

print("\nData availability summary:")
print(summary)

print("\nPrice data preview:")
print(prices.tail())

print("\nDownload complete.")