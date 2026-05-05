"""
金融数据下载脚本。

数据源: Yahoo Finance (yfinance)
标的: S&P 500 指数 (^GSPC) + VIX (^VIX) + 成分股
时间范围: 2015-01-01 ~ 2025-12-31
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# S&P 500 成分股列表 (取前 50 只流动性最高的)
SP500_TOP50 = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JNJ", "JPM", "V", "XOM", "PG", "MA", "HD", "CVX", "MRK",
    "LLY", "ABBV", "PEP", "KO", "COST", "AVGO", "WMT", "MCD", "CSCO",
    "TMO", "ACN", "ABT", "CRM", "LIN", "DHR", "ADBE", "CMCSA", "NKE",
    "TXN", "NEE", "PM", "BMY", "ORCL", "UNP", "RTX", "HON", "QCOM",
    "LOW", "UPS", "AMGN", "INTC", "BA",
]


def download_finance_data(
    output_dir: str = "data/finance",
    start_date: str = "2015-01-01",
    end_date: str = "2025-12-31",
    n_stocks: int = 50,
) -> dict[str, pd.DataFrame]:
    """
    下载金融数据并保存。

    参数:
        output_dir: 输出目录
        start_date: 起始日期
        end_date: 结束日期
        n_stocks: 使用的成分股数量

    返回:
        dict 包含 "index", "vix", "stocks" 三个 DataFrame
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 下载 S&P 500 指数
    print("下载 S&P 500 指数 (^GSPC)...")
    index_data = yf.download("^GSPC", start=start_date, end=end_date, progress=False)
    index_prices = index_data["Close"].dropna()
    index_prices.to_csv(output_path / "sp500_index.csv")
    print(f"  -> {len(index_prices)} 个交易日")

    # 下载 VIX (外生 anchor)
    print("下载 VIX 指数 (^VIX)...")
    vix_data = yf.download("^VIX", start=start_date, end=end_date, progress=False)
    vix_prices = vix_data["Close"].dropna()
    vix_prices.to_csv(output_path / "vix.csv")
    print(f"  -> {len(vix_prices)} 个交易日")

    # 下载个股
    tickers = SP500_TOP50[:n_stocks]
    print(f"下载 {len(tickers)} 只个股...")
    stocks_data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    stocks_prices = stocks_data["Close"].dropna(axis=1, how="all")
    stocks_prices.to_csv(output_path / "stocks.csv")
    print(f"  -> {stocks_prices.shape[1]} 只股票, {stocks_prices.shape[0]} 个交易日")

    return {
        "index": index_prices,
        "vix": vix_prices,
        "stocks": stocks_prices,
    }


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    计算对数收益率。

    参数:
        prices: 价格 DataFrame (index=日期, columns=标的)

    返回:
        对数收益率 DataFrame
    """
    log_returns = np.log(prices / prices.shift(1)).dropna()
    return log_returns


if __name__ == "__main__":
    data = download_finance_data()
    # 计算指数的对数收益率
    index_returns = compute_log_returns(pd.DataFrame(data["index"]))
    print(f"\n指数收益率序列长度: {len(index_returns)}")
    print(f"收益率统计:\n{index_returns.describe()}")
