"""
能源数据下载脚本。

支持多种数据源 (按优先级):
  1. ENTSOE Transparency Platform (entsoe-py, 需要免费 API key)
  2. Kaggle 公开数据集
  3. Fallback: 使用 Yahoo Finance 下载欧洲天然气/电力 ETF 作为代理

基准国: 德国 (DE), 其他国家做 sensitivity
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


def download_energy_entsoe(
    output_dir: str = "data/energy",
    start_date: str = "2019-01-01",
    end_date: str = "2025-06-30",
    api_key: str = None,
    country_code: str = "DE_LU",
) -> pd.DataFrame:
    """
    从 ENTSOE Transparency Platform 下载 day-ahead 电力价格。
    需要免费注册获取 API key: https://transparency.entsoe.eu/

    参数:
        output_dir: 输出目录
        start_date: 起始日期
        end_date: 结束日期
        api_key: ENTSOE API key (也可通过环境变量 ENTSOE_API_KEY 设置)
        country_code: 国家/区域代码 (DE_LU = 德国-卢森堡)

    返回:
        day-ahead 价格 DataFrame
    """
    try:
        from entsoe import EntsoePandasClient
    except ImportError:
        print("entsoe-py 未安装。运行: pip install entsoe-py")
        return None

    if api_key is None:
        api_key = os.environ.get("ENTSOE_API_KEY")
    if api_key is None:
        print("需要 ENTSOE API key。设置环境变量 ENTSOE_API_KEY 或传入 api_key 参数。")
        print("免费注册: https://transparency.entsoe.eu/")
        return None

    client = EntsoePandasClient(api_key=api_key)
    start = pd.Timestamp(start_date, tz="Europe/Berlin")
    end = pd.Timestamp(end_date, tz="Europe/Berlin")

    print(f"从 ENTSOE 下载 {country_code} day-ahead 价格...")
    prices = client.query_day_ahead_prices(country_code, start=start, end=end)

    # 转为日频 (取每日均价)
    daily_prices = prices.resample("D").mean().dropna()
    daily_prices.index = daily_prices.index.tz_localize(None)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    daily_prices.to_csv(output_path / f"electricity_price_{country_code}.csv")
    print(f"  -> {len(daily_prices)} 个交易日")

    return daily_prices


def download_energy_yahoo_proxy(
    output_dir: str = "data/energy",
    start_date: str = "2019-01-01",
    end_date: str = "2025-06-30",
) -> pd.DataFrame:
    """
    Fallback: 使用 Yahoo Finance 下载欧洲天然气期货 (TTF) 作为能源价格代理。
    TTF (Dutch Title Transfer Facility) 是欧洲天然气基准价格,
    与电力价格高度相关 (尤其在 2021-2023 能源危机期间)。

    参数:
        output_dir: 输出目录
        start_date: 起始日期
        end_date: 结束日期

    返回:
        天然气价格 DataFrame
    """
    import yfinance as yf

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # TTF 天然气期货 (Yahoo ticker: TTF=F)
    # 备选: 欧洲天然气 ETF (EGAS.L) 或 US Natural Gas (NG=F)
    tickers_to_try = ["TTF=F", "NG=F"]

    for ticker in tickers_to_try:
        print(f"尝试下载 {ticker}...")
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if len(data) > 100:
            prices = data["Close"].dropna().squeeze()
            prices.to_csv(output_path / "energy_proxy.csv")
            print(f"  -> {len(prices)} 个交易日 (使用 {ticker})")
            return prices

    print("所有能源数据源尝试失败。")
    return None


def download_energy_data(
    output_dir: str = "data/energy",
    start_date: str = "2019-01-01",
    end_date: str = "2025-06-30",
    entsoe_api_key: str = None,
) -> pd.DataFrame:
    """
    按优先级尝试下载能源数据。

    参数:
        output_dir: 输出目录
        start_date: 起始日期
        end_date: 结束日期
        entsoe_api_key: ENTSOE API key (可选)

    返回:
        价格 DataFrame
    """
    # 优先尝试 ENTSOE
    result = download_energy_entsoe(
        output_dir, start_date, end_date, api_key=entsoe_api_key
    )
    if result is not None and len(result) > 100:
        return result

    print("ENTSOE 不可用，尝试 Yahoo Finance 代理...")
    result = download_energy_yahoo_proxy(output_dir, start_date, end_date)
    if result is not None:
        return result

    print("所有数据源失败。请手动下载数据到 data/energy/ 目录。")
    return None


# 已知能源 regime 事件日期 (用于外生 anchor)
ENERGY_REGIME_EVENTS = [
    "2020-03-15",  # COVID 封锁导致用电需求骤降
    "2021-09-01",  # 天然气价格开始飙升
    "2022-02-24",  # 俄乌冲突开始
    "2022-09-26",  # Nord Stream 管道破坏
    "2023-01-01",  # 政策干预后价格回落
]


if __name__ == "__main__":
    data = download_energy_data()
    if data is not None:
        log_returns = np.log(data / data.shift(1)).dropna()
        print(f"\n能源价格收益率序列长度: {len(log_returns)}")
