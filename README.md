# AI Infrastructure Portfolio Backtest

This project tests whether AI infrastructure stocks would have outperformed traditional technology benchmarks.

The analysis compares AI-related portfolios against **QQQ** and **SPY** using historical price data from 2019 to 2026.

## Project Overview

The project compares:

* Pure AI Technology stocks
* AI Infrastructure Core stocks
* AI Infrastructure with Semiconductors
* Mixed AI portfolio
* QQQ
* SPY

The aim is to test whether AI infrastructure provides useful exposure to the AI investment theme beyond large technology stocks.

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the scripts in order:

```bash
python scripts/01_download_prices.py
python scripts/02_prepare_returns.py
python scripts/03_build_portfolios.py
python scripts/04_performance_metrics.py
python scripts/05_create_charts.py
python scripts/06_subperiod_analysis.py
python scripts/07_robustness_tests.py
python scripts/08_factor_regressions.py
python scripts/09_prepare_report_tables.py
python scripts/10_create_report_figures.py
```

## Tools Used

* Python
* pandas
* numpy
* matplotlib
* yfinance
* statsmodels
* Fama-French factor data

## Disclaimer
This project is for academic and educational purposes only. It is not investment advice.
