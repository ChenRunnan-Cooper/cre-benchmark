# Datasheet for CRE Benchmark Datasets

Following the framework of Gebru et al. (2021), "Datasheets for Datasets."

---

## Motivation

**For what purpose was the dataset created?**
To evaluate time series forecasting models at regime transitions in financial and energy markets, as part of the Cross-Regime Evaluation (CRE) benchmark protocol.

**Who created the dataset and on behalf of which entity?**
The authors of this paper, for academic research purposes (NeurIPS 2026 Evaluations \& Datasets Track submission).

**Who funded the creation of the dataset?**
No external funding. The data is sourced from publicly available APIs.

---

## Composition

### Financial Domain

**What do the instances represent?**
Daily adjusted closing prices of 21 equity time series: the S&P 500 index (^GSPC) and 20 constituent stocks (AAPL, MSFT, AMZN, GOOGL, META, TSLA, BRK-B, UNH, JNJ, JPM, V, XOM, PG, MA, HD, CVX, MRK, LLY, ABBV, PEP).

**How many instances are there?**
Approximately 2,765 trading days per series (2015-01-01 to 2025-12-31), totaling ~58,000 data points across 21 series.

**Does the dataset contain all possible instances or is it a sample?**
It contains all available trading days from Yahoo Finance for the specified period. Non-trading days (weekends, holidays) are excluded by construction. Missing values from stock suspensions are forward-filled.

**What data does each instance consist of?**
Each instance is a (date, adjusted_close_price) pair. The VIX index (^VIX) is additionally downloaded for regime detection but is not used as a forecasting target.

**Is there a label or target associated with each instance?**
No explicit labels. Regime labels are derived algorithmically: high-volatility regimes are periods where VIX exceeds a threshold (default theta=25), with short regimes (<30 days) merged. Transition windows are +/-10 trading days around each regime boundary.

**Is any information missing from individual instances?**
Occasional missing values due to stock suspensions or data gaps (estimated <1% per series). These are forward-filled during preprocessing. Series with >20% missing data are excluded.

**Are there any errors, sources of noise, or redundancies?**
Yahoo Finance data may contain corporate action adjustments (splits, dividends) that can create artificial discontinuities. We use adjusted close prices to mitigate this. The VIX-based regime detection may not perfectly align with all asset-specific regime changes.

### Energy Commodity Domain

**What do the instances represent?**
Daily futures prices for three energy commodities: Natural Gas (NG=F), WTI Crude Oil (CL=F), and Brent Crude Oil (BZ=F).

**How many instances are there?**
Approximately 1,500 trading days per commodity (2019-01-01 to 2025-06-30), totaling ~4,500 data points.

**What data does each instance consist of?**
Each instance is a (date, futures_close_price) pair.

**Is there a label or target associated with each instance?**
Regime labels are defined by known structural events: COVID demand collapse (Mar 2020), natural gas price surge (Sep 2021), Russia-Ukraine conflict (Feb 2022), Nord Stream disruption (Sep 2022), and price stabilization (2023).

### European Electricity Domain

**What do the instances represent?**
Daily mean day-ahead electricity auction prices (EUR/MWh) for three European bidding zones: Germany (DE-LU), France (FR), and Spain (ES).

**How many instances are there?**
Approximately 2,374 days per market (2019-01-01 to 2025-06-30), totaling ~7,100 data points.

**What data does each instance consist of?**
Each instance is a (date, daily_mean_price_EUR_per_MWh) pair, computed as the mean of 24 hourly day-ahead auction prices.

**What is the data-generating process?**
Electricity prices are set by physical supply-demand auctions, driven by weather, generation mix, fuel costs, and policy. They differ fundamentally from financial asset prices: they can go negative (Germany: 18 days, min = -50.1 EUR/MWh; France: 7 days), and exhibited extreme spikes during the 2022 energy crisis (Germany: 705 EUR/MWh).

**Data source.**
Fraunhofer ISE Energy Charts API (public, no authentication required). URL: `https://api.energy-charts.info/price`.

**Is there a label or target associated with each instance?**
Same event-based regime labels as energy commodities (5 events, 6 regimes per market).

---

## Collection Process

**How was the data collected?**
Financial and energy commodity data: via the `yfinance` Python library (Yahoo Finance API). European electricity data: via the Fraunhofer ISE Energy Charts API (public REST endpoint, no authentication). Download scripts are provided in `data/download_finance.py`, `data/download_energy.py`, and `experiments/layer1_static/run_electricity_experiment.py`.

**What mechanisms or procedures were used to collect the data?**
Automated API calls: `yfinance.download()` for financial/commodity data; `requests.get()` to the Energy Charts API for electricity data. No manual data entry.

**Who was involved in the data collection process?**
The paper authors. No third-party data collectors.

**Over what timeframe was the data collected?**
The data was downloaded in March-April 2026 but covers historical periods (2015-2025 for finance, 2019-2025 for energy commodities and European electricity).

**Were any ethical review processes conducted?**
Not applicable. All data is publicly available market data with no personally identifiable information.

---

## Preprocessing / Cleaning / Labeling

**Was any preprocessing applied?**
- Missing values: forward-filled, then back-filled for any remaining NaN at the start
- Series validation: only series with >80% non-missing data are included
- No normalization is applied at the dataset level; models handle their own normalization

**Was the raw data saved in addition to the preprocessed data?**
The download scripts fetch raw data from Yahoo Finance. No separate raw data archive is maintained because the data can be re-downloaded at any time.

**Is the software used to preprocess the data available?**
Yes, in `data/download_finance.py` and `data/download_energy.py`.

---

## Uses

**Has the dataset been used for any tasks already?**
Yes, for the experiments reported in this paper: evaluating 6 forecasting models under the CRE protocol.

**What (other) tasks could the dataset be used for?**
- Benchmarking additional time series models at regime transitions
- Studying the relationship between volatility regimes and forecast accuracy
- Evaluating online/adaptive learning methods

**Is there anything about the composition of the dataset or the way it was collected that might impact future uses?**
- Yahoo Finance data may be revised retroactively (corporate actions, corrections)
- Re-downloading may yield slightly different values if Yahoo Finance updates its adjustment methodology
- The VIX-based regime labels are specific to our experimental design; other regime definitions are possible

---

## Distribution

**How will the dataset be distributed?**
Via download scripts in the code repository. The scripts fetch data directly from Yahoo Finance.

**When will the dataset be distributed?**
The download scripts are available upon paper submission.

**Will the dataset be distributed under a copyright or intellectual property license?**
The code (including download scripts) is distributed under the Apache 2.0 License. The underlying market data is subject to Yahoo Finance's terms of service.

---

## Maintenance

**Who is supporting/hosting/maintaining the dataset?**
The paper authors maintain the download scripts. Yahoo Finance hosts the underlying data.

**Will the dataset be updated?**
The download scripts can be re-run to extend the time range. No automatic updates are planned.

**If others want to extend/augment/build on this dataset, is there a mechanism for doing so?**
Yes. The download scripts accept configurable date ranges and ticker lists. Additional assets or time periods can be added by modifying the configuration.

---

## References

Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daume III, H., & Crawford, K. (2021). Datasheets for Datasets. Communications of the ACM, 64(12), 86-92.
