"""
高确信度集中策略 — 目标月均2%+
核心理念:
1. 只选3-8只最强信号股票 (集中火力)
2. 多时间框架确认 (日线反转 + 周线支撑)
3. 浮动止盈 (5-15% 根据ATR动态)
4. 严格风控 (7-8%硬止损 + ATR追踪)
5. 市场宽度现金管理 (熊市空仓保本)
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from strategy_v2 import compute_all_factors, DEFAULT_WEIGHTS


def multi_timeframe_score(df: pd.DataFrame) -> dict:
    """
    多时间框架综合评分

    日线(短期): 超跌反弹信号
    周线(中期): 趋势位置 + 支撑位
    综合: 短期反弹在中期支撑位上 → 高确信度
    """
    if len(df) < 60:
        return {"score": -99, "detail": {}}

    df_f = compute_all_factors(df)
    last = df_f.iloc[-1]
    close = last["Close"]

    scores = {}

    # ===== 日线信号 (短期反转) =====
    # 5日反转
    rev5 = last.get("rev_5d", 0)
    s_rev5 = min(1.0, max(0, rev5 / 15))  # 0~15%映射到0~1
    scores["rev_5d"] = s_rev5

    # 10日反转
    rev10 = last.get("rev_10d", 0)
    s_rev10 = min(1.0, max(0, rev10 / 20))
    scores["rev_10d"] = s_rev10

    # RSI超卖
    rsi_os = last.get("rsi_oversold", 0)
    s_rsi = min(1.0, max(0, rsi_os / 30))
    scores["rsi"] = s_rsi

    # 下影线
    shadow = last.get("lower_shadow", 0)
    s_shadow = min(1.0, shadow / 60)
    scores["shadow"] = s_shadow

    # ===== 周线信号 (中期位置) =====
    # 距20日高点距离 (均值回归)
    hh_dist = last.get("hh_distance", 0)
    s_hh = min(1.0, max(0, (hh_dist - 3) / 15)) if hh_dist > 3 else 0
    scores["hh_distance"] = s_hh

    # MA60支撑
    ma60_sup = last.get("ma60_support", 0)
    s_ma60 = ma60_sup / 100
    scores["ma60"] = s_ma60

    # 低点支撑
    low_sup = last.get("low_support", 0)
    s_low = low_sup / 100
    scores["low"] = s_low

    # ===== 量价确认 =====
    # 卖压衰竭
    sell_ex = last.get("selling_exhaust", 0)
    s_sell = min(1.0, max(0, sell_ex / 50))
    scores["sell_exhaust"] = s_sell

    # 放量买入
    buy_vol = last.get("buy_volume", 0)
    s_buy = min(1.0, buy_vol / 100)
    scores["buy_volume"] = s_buy

    # ===== 风控因子 =====
    # 低波动
    low_vol = last.get("low_vol", 0)
    s_lv = 0.5 + low_vol / 50  # 居中
    scores["low_vol"] = max(0, min(1, s_lv))

    # ATR收缩
    atr_sh = last.get("atr_shrink", 0)
    s_atr = min(1.0, max(0, atr_sh / 20))
    scores["atr_shrink"] = s_atr

    # ===== 综合评分(加权) =====
    weights = {
        "rev_5d": 0.15, "rev_10d": 0.12, "rsi": 0.10, "shadow": 0.05,
        "hh_distance": 0.12, "ma60": 0.10, "low": 0.08,
        "sell_exhaust": 0.10, "buy_volume": 0.08,
        "low_vol": 0.05, "atr_shrink": 0.05,
    }

    total_score = sum(scores[k] * weights[k] for k in weights)
    # 映射到0-100
    total_score = total_score * 100

    return {
        "score": round(total_score, 2),
        "detail": {k: round(v, 2) for k, v in scores.items()},
    }


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    """计算ATR"""
    if len(df) < period:
        return np.nan
    h = df["High"].tail(period)
    l = df["Low"].tail(period)
    c_prev = df["Close"].shift(1).tail(period)
    tr = np.maximum(h.values - l.values,
                   np.maximum(abs(h.values - c_prev.values),
                             abs(l.values - c_prev.values)))
    return float(tr.mean())


def compute_stop_levels(entry_price: float, atr: float, df: pd.DataFrame) -> dict:
    """计算止损止盈水平"""
    close = df["Close"].iloc[-1]

    # 硬止损: 7%或2*ATR, 取大的那个
    atr_pct = atr / close * 100
    hard_stop = entry_price * (1 - max(0.07, 2.5 * atr_pct / 100))

    # ATR追踪止损初始水平
    trail_stop = entry_price - 2.0 * atr

    # 止盈目标 (基于ATR倍数)
    tp1 = entry_price * (1 + 2.0 * atr_pct / 100)  # 2R止盈
    tp2 = entry_price * (1 + 3.5 * atr_pct / 100)  # 3.5R止盈
    tp3 = entry_price * (1 + 5.0 * atr_pct / 100)  # 5R止盈

    return {
        "hard_stop": round(hard_stop, 2),
        "trail_stop": round(trail_stop, 2),
        "tp1": round(tp1, 2),
        "tp2": round(tp2, 2),
        "tp3": round(tp3, 2),
        "atr_pct": round(atr_pct, 2),
    }


def rank_concentrated(
    stock_data: dict,
    min_price: float = 5.0,
    min_daily_value: float = 50_000_000,
) -> pd.DataFrame:
    """
    集中选股: 只选出最强信号的5-8只
    """
    rows = []
    for sym, df in stock_data.items():
        try:
            if len(df) < 60:
                continue

            last = df.iloc[-1]
            close = last["Close"]
            if pd.isna(close) or close < min_price:
                continue

            # 成交额过滤 (提高门槛到5000万)
            avg_vol = df["Volume"].rolling(20).mean().iloc[-1]
            if pd.notna(avg_vol) and avg_vol * close < min_daily_value:
                continue

            # ATR过滤
            atr = compute_atr(df)
            if pd.isna(atr) or atr <= 0:
                continue
            atr_pct = atr / close * 100
            if atr_pct < 2.0 or atr_pct > 6.0:
                continue

            # MA60过滤
            ma60 = df["Close"].rolling(60).mean().iloc[-1]
            if pd.notna(ma60) and ma60 > 0 and close < ma60 * 0.88:
                continue

            # 评分
            result = multi_timeframe_score(df)
            total_score = result["score"]

            if total_score < 0:
                continue

            stop_levels = compute_stop_levels(close, atr, df)

            rows.append({
                "股票代码": sym,
                "综合得分": total_score,
                "现价": round(close, 2),
                "ATR%": round(atr_pct, 2),
                "止损价": stop_levels["hard_stop"],
                "止盈1": stop_levels["tp1"],
                "止盈2": stop_levels["tp2"],
                "MA60": round(ma60, 2),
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


if __name__ == "__main__":
    import datetime
    from data_fetcher import get_batch
    from config import STOCK_POOL

    today = datetime.date.today()
    start = (today - datetime.timedelta(days=500)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    stock_data = get_batch(STOCK_POOL[:100], start, end, min_data_days=60)
    print(f"Valid stocks: {len(stock_data)}")

    if stock_data:
        rank_df = rank_concentrated(stock_data)
        if not rank_df.empty:
            print(f"\nTop 10 concentrated picks:")
            print(rank_df.head(10).to_string())
            print(f"\nScore distribution:")
            print(f"  Mean: {rank_df['综合得分'].mean():.1f}")
            print(f"  >= 70: {(rank_df['综合得分'] >= 70).sum()}")
            print(f"  >= 60: {(rank_df['综合得分'] >= 60).sum()}")
