"""
策略引擎 V2 — 数据驱动的均值回归选股
因子选择由 factor_mining.py IC分析决定
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from stock_screener import compute_factors


def compute_all_factors(df: pd.DataFrame) -> pd.DataFrame:
    """计算所有候选因子 (复用factor_mining的因子集)"""
    out = df.copy()
    c = out["Close"]
    h = out["High"]
    l = out["Low"]
    v = out["Volume"]
    o = out["Open"]

    out["MA5"] = c.rolling(5).mean()
    out["MA10"] = c.rolling(10).mean()
    out["MA20"] = c.rolling(20).mean()
    out["MA60"] = c.rolling(60).mean()

    tr = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1))))
    out["ATR14"] = tr.rolling(14).mean()

    # === 均值回归 ===
    out["rev_5d"] = -(c.pct_change(5) * 100)
    out["rev_10d"] = -(c.pct_change(10) * 100)
    ret20 = c.pct_change(20) * 100
    out["rev_20d"] = -ret20
    out.loc[ret20 < -25, "rev_20d"] = out["rev_20d"] * 0.3
    out.loc[ret20 > 15, "rev_20d"] = out["rev_20d"] * 0.3

    high20 = c.rolling(20).max()
    out["hh_distance"] = -(c / high20 - 1) * 100

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    out["rsi_oversold"] = 100 - rsi

    # === 波动收敛 ===
    atr14 = out["ATR14"]
    out["atr_shrink"] = -(atr14 / atr14.rolling(20).mean() - 1) * 100
    bb_std = c.rolling(20).std()
    bb_width = (bb_std * 2) / out["MA20"] * 100
    out["bb_shrink"] = -(bb_width / bb_width.rolling(20).mean() - 1) * 100

    mas = pd.DataFrame({"ma5": out["MA5"], "ma10": out["MA10"],
                        "ma20": out["MA20"], "ma60": out["MA60"]})
    ma_spread = (mas.max(axis=1) - mas.min(axis=1)) / mas.mean(axis=1) * 100
    out["ma_crush"] = -ma_spread

    # === 量价 ===
    dn_vol_ratio = (v * (c < o)).rolling(20).sum() / v.rolling(20).sum().replace(0, 1)
    out["selling_exhaust"] = -dn_vol_ratio * 100

    up_vol = v * (c > o)
    up_vol_ratio = up_vol.rolling(5).sum() / v.rolling(5).sum().replace(0, 1)
    out["buy_volume"] = up_vol_ratio * 100

    # === 支撑位 ===
    ma60 = out["MA60"]
    ma60_slope = (ma60 - ma60.shift(10)) / ma60.shift(10) * 100
    dist_ma60 = (c / ma60 - 1) * 100
    out["ma60_support"] = np.where(
        (dist_ma60 > 0) & (dist_ma60 < 8) & (ma60_slope > -1),
        100 - abs(dist_ma60 - 3) * 10, 0
    )

    low20 = c.rolling(20).min()
    dist_low = (c / low20 - 1) * 100
    out["low_support"] = np.where(dist_low < 5, 100 - dist_low * 20, 0)

    # === 形态 ===
    down_streak = (c < c.shift(1)).astype(int)
    out["down_streak"] = down_streak.groupby((down_streak == 0).cumsum()).cumsum()

    lower_shadow = np.where(c > o, l - o, l - c) / (h - l).replace(0, 1) * 100
    out["lower_shadow"] = lower_shadow.clip(0, 100)

    daily_range = (h - l) / c * 100
    out["range_shrink"] = -(daily_range / daily_range.rolling(20).mean() - 1) * 100

    # === 风险 ===
    dn_std = c.pct_change().clip(upper=0).rolling(20).std() * np.sqrt(252) * 100
    out["downside_vol"] = -dn_std

    ret_1d = c.pct_change()
    avg_up = ret_1d.clip(lower=0).rolling(20).mean()
    avg_dn = (-ret_1d.clip(upper=0)).rolling(20).mean()
    out["asymmetry"] = (avg_up / avg_dn.replace(0, 1) - 1) * 100

    vol_20d = c.pct_change().rolling(20).std() * np.sqrt(252) * 100
    out["low_vol"] = -vol_20d

    peak20 = c.rolling(20).max()
    out["drawdown"] = -(c / peak20 - 1) * 100

    return out


# 因子权重基于ICIR优化 (factor_mining.py 实证结果, N=13179样本点)
# ICIR: 低点支撑(0.30) > 低波动(0.26) > 5日反转(0.22) > 10日反转(0.20) = 20日反转(0.20) > 均线收敛(0.19) > 下行波动(0.18) > RSI超卖(0.16) > ATR收缩(0.12) > MA60支撑(0.11)
DEFAULT_FACTOR_POOL = [
    "low_support", "low_vol", "rev_5d", "rev_10d", "rev_20d",
    "ma_crush", "downside_vol", "rsi_oversold", "atr_shrink", "ma60_support",
]

# ICIR归一化权重
_ICIR_VALUES = {
    "low_support": 0.3008, "low_vol": 0.2634,
    "rev_5d": 0.2186, "rev_10d": 0.2038, "rev_20d": 0.2028,
    "ma_crush": 0.1916, "downside_vol": 0.1783,
    "rsi_oversold": 0.1646, "atr_shrink": 0.1169, "ma60_support": 0.1122,
}
_TOTAL_ICIR = sum(_ICIR_VALUES.values())
DEFAULT_WEIGHTS = {k: v / _TOTAL_ICIR for k, v in _ICIR_VALUES.items()}


def compute_composite(df: pd.DataFrame, factor_weights: Dict[str, float] = None) -> pd.Series:
    """计算综合得分 (标准化后加权)"""
    if factor_weights is None:
        factor_weights = DEFAULT_WEIGHTS

    factors = [f for f in factor_weights if f in df.columns]
    if not factors:
        return pd.Series(0, index=df.index)

    # Z-score标准化每个因子
    scores = pd.DataFrame(index=df.index)
    for f in factors:
        col = df[f].dropna()
        if len(col) < 10:
            scores[f] = 0
        else:
            mean, std = col.mean(), col.std()
            if std == 0:
                scores[f] = 0
            else:
                scores[f] = (df[f] - mean) / std

    tw = sum(factor_weights.get(f, 0) for f in factors)
    if tw == 0:
        return pd.Series(0, index=df.index)

    composite = sum(scores[f] * factor_weights.get(f, 0) / tw for f in factors)
    return composite


def rank_stocks_v2(
    stock_data: dict,
    factor_weights: Dict[str, float] = None,
    min_daily_value: float = 30_000_000,
    min_price: float = 3.0,
    max_positions: int = 8,
) -> pd.DataFrame:
    """V2选股排名"""
    if factor_weights is None:
        factor_weights = DEFAULT_WEIGHTS

    rows = []
    for sym, df in stock_data.items():
        try:
            df_f = compute_all_factors(df)
            last = df_f.iloc[-1]

            close = last["Close"]
            if pd.isna(close) or close < min_price:
                continue

            # 成交额过滤
            daily_value = (df_f["Volume"] * df_f["Close"]).rolling(20).mean().iloc[-1]
            if pd.notna(daily_value) and daily_value < min_daily_value:
                continue

            # ATR过滤
            atr14 = last.get("ATR14", np.nan)
            if pd.notna(atr14) and atr14 > 0:
                atr_pct = atr14 / close * 100
                if atr_pct < 1.5 or atr_pct > 7.0:
                    continue

            # MA60方向过滤
            ma60 = last.get("MA60", np.nan)
            if pd.notna(ma60) and ma60 > 0 and close < ma60 * 0.90:
                continue

            composite = compute_composite(df_f, factor_weights).iloc[-1]

            rows.append({
                "股票代码": sym,
                "综合得分": round(composite, 2),
                "现价": round(close, 2),
                "MA20": round(last.get("MA20", 0), 2),
                "MA60": round(last.get("MA60", 0), 2),
            })

        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    df_rank = pd.DataFrame(rows)
    df_rank = df_rank.sort_values("综合得分", ascending=False).reset_index(drop=True)
    df_rank.index = df_rank.index + 1
    df_rank.index.name = "排名"
    return df_rank
