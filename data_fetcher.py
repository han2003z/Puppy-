"""
A股数据获取模块 — 基于 Yahoo Finance
特点：智能缓存、自动重试、停牌检测、复权价格处理
"""
import os
import time
import pickle
import hashlib
import datetime
import numpy as np
import pandas as pd
import yfinance as yf

# 关闭 yfinance 的冗长日志
import logging
logging.getLogger("yfinance").setLevel(logging.WARNING)


def _ticker(symbol: str) -> str:
    """A股代码 → Yahoo Finance Ticker 格式"""
    s = str(symbol).zfill(6)
    if s.startswith(("6", "5")):
        return f"{s}.SS"
    if s.startswith(("0", "3", "1")):
        return f"{s}.SZ"
    if s.startswith(("4", "8")):
        return f"{s}.BJ"
    return symbol


def _cache_path(symbol: str, start: str, end: str) -> str:
    key = hashlib.md5(f"{symbol}_{start}_{end}".encode()).hexdigest()
    os.makedirs("data_cache", exist_ok=True)
    return f"data_cache/{key}.pkl"


def get_daily(symbol: str, start: str, end: str,
              use_cache: bool = True, max_retries: int = 3) -> pd.DataFrame:
    """
    获取A股日线数据，带缓存和重试

    Args:
        symbol: 6位股票代码 (如 '000001')
        start: 开始日期 'YYYYMMDD'
        end: 结束日期 'YYYYMMDD'
        use_cache: 是否使用本地缓存
        max_retries: 最大重试次数

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume]
        空DataFrame表示获取失败
    """
    cache_file = _cache_path(symbol, start, end)
    if use_cache and os.path.exists(cache_file):
        try:
            with open(cache_file, "rb") as f:
                df = pickle.load(f)
            if not df.empty:
                return df.copy()
        except Exception:
            pass

    ticker = _ticker(symbol)
    start_fmt = f"{start[:4]}-{start[4:6]}-{start[6:]}"
    end_dt = datetime.datetime.strptime(end, "%Y%m%d") + datetime.timedelta(days=1)
    end_fmt = end_dt.strftime("%Y-%m-%d")

    for attempt in range(max_retries):
        try:
            df = yf.download(ticker, start=start_fmt, end=end_fmt,
                             progress=False, auto_adjust=True)

            if df.empty:
                time.sleep(1)
                continue

            # 处理 MultiIndex 列名
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)

            needed = ["Open", "High", "Low", "Close", "Volume"]
            available = [c for c in needed if c in df.columns]
            if len(available) < 4:
                time.sleep(1)
                continue

            df = df[available]
            if "Volume" not in df.columns:
                df["Volume"] = 0

            # 过滤掉全0行（停牌期间）
            df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]

            if len(df) < 30:
                return pd.DataFrame()  # 数据太少，没有分析价值

            if use_cache and len(df) >= 30:
                with open(cache_file, "wb") as f:
                    pickle.dump(df, f)

            return df

        except Exception:
            time.sleep(1.5 ** attempt)  # 指数退避

    return pd.DataFrame()


def is_suspended(df: pd.DataFrame, days: int = 5) -> bool:
    """检查最近N天是否停牌（无成交）"""
    if df.empty:
        return True
    recent = df.tail(days)
    return (recent["Volume"] == 0).all() or len(recent) < days


def get_batch(symbols: list, start: str, end: str,
              progress_callback=None, min_data_days: int = 50) -> dict:
    """
    批量获取股票数据

    Args:
        symbols: 股票代码列表
        start/end: 日期范围
        progress_callback: 可选进度回调 fn(current, total, symbol)
        min_data_days: 最少需要的数据天数

    Returns:
        {symbol: DataFrame} — 只有成功获取足够数据的才会出现
    """
    results = {}
    total = len(symbols)
    for i, sym in enumerate(symbols):
        if progress_callback:
            progress_callback(i, total, sym)
        df = get_daily(sym, start, end, use_cache=True)
        if not df.empty and len(df) >= min_data_days and not is_suspended(df):
            results[sym] = df
        time.sleep(0.3)  # 礼貌限速，避免被Yahoo拉黑
    return results


# ================= 测试 =================
if __name__ == "__main__":
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=500)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    df = get_daily("000001", start, end)
    print(f"000001: {len(df)} rows, suspended: {is_suspended(df)}")
    print(df.head())
