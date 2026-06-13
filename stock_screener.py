"""
选股引擎 — 多因子评分 + 趋势跟踪
核心理念：只在上升趋势中选股，追涨不抄底
"""
import numpy as np
import pandas as pd
from config import (
    FACTOR_WEIGHTS, MA_SHORT, MA_MID, MA_LONG, MA_TREND,
    MIN_PRICE, MIN_AVG_VOLUME, MIN_DAILY_VALUE,
    MIN_ATR_PCT, MAX_ATR_PCT, MIN_MA60_SLOPE,
)


def _ma_slope(series: pd.Series, periods: int = 10) -> float:
    """计算均线近N日斜率 (线性回归), 返回年化百分比"""
    s = series.dropna().tail(periods)
    if len(s) < max(5, periods // 2):
        return 0.0
    x = np.arange(len(s))
    slope = np.polyfit(x, s.values, 1)[0]
    return (slope / s.values[-1]) * 252 * 100  # 年化%


def compute_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算所有选股因子的原始值

    Returns:
        DataFrame with factor columns appended
    """
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    # ---- 均线 ----
    out["MA5"] = close.rolling(MA_SHORT).mean()
    out["MA10"] = close.rolling(MA_MID).mean()
    out["MA20"] = close.rolling(MA_LONG).mean()
    out["MA60"] = close.rolling(MA_TREND).mean()

    # ---- ATR (14日平均真实波幅) ----
    tr = np.maximum(
        high - low,
        np.maximum(
            abs(high - close.shift(1)),
            abs(low - close.shift(1)),
        ),
    )
    out["ATR14"] = tr.rolling(14).mean()

    # ---- 成交量均线 ----
    out["Vol_MA20"] = volume.rolling(20).mean()
    out["Vol_MA60"] = volume.rolling(60).mean()

    return out


def score_trend_alignment(df: pd.DataFrame) -> float:
    """
    均线多头排列得分 — 真正的多头排列要求均线向上
    MA5 > MA10 > MA20 > MA60 且 MA20/MA60 斜率向上 得满分
    均线相对位置正确但方向向下 = 假排列 (死猫反弹)
    """
    last = df.iloc[-1]
    score = 0.0
    total = 3.0

    if pd.notna(last.get("MA5")) and pd.notna(last.get("MA10")):
        if last["MA5"] > last["MA10"]:
            score += 1.0
    if pd.notna(last.get("MA10")) and pd.notna(last.get("MA20")):
        if last["MA10"] > last["MA20"]:
            score += 1.0
    if pd.notna(last.get("MA20")) and pd.notna(last.get("MA60")):
        if last["MA20"] > last["MA60"]:
            score += 1.0

    alignment_score = score / total * 100

    # 关键修复: 均线方向决定排列真假
    slope_ma20 = _ma_slope(df["MA20"], 10)
    slope_ma60 = _ma_slope(df["MA60"], 10)

    # MA20下行 → 假多头排列, 大打折扣
    if slope_ma20 < -5:       # MA20明显下滑
        alignment_score *= 0.3
    elif slope_ma20 < 0:       # MA20微跌
        alignment_score *= 0.5

    # MA60下行 → 长期趋势向下, 进一步扣分
    if slope_ma60 < -3:
        alignment_score *= 0.5
    elif slope_ma60 < 0:
        alignment_score *= 0.7

    return alignment_score


def score_momentum(df: pd.DataFrame) -> float:
    """
    动量得分 — 追涨不抄底
    20日动量为主, 60日动量为趋势确认
    跌了60天的股票就算反弹10天也不追
    """
    close = df["Close"]
    if len(close) < 60:
        return 0.0

    ret_20d = (close.iloc[-1] / close.iloc[-20] - 1) * 100
    ret_10d = (close.iloc[-1] / close.iloc[-10] - 1) * 100
    ret_60d = (close.iloc[-1] / close.iloc[-60] - 1) * 100

    # 60日趋势过滤: 长期在跌的股票, 短期反弹不可信
    if ret_60d < -30:
        return 0.0              # 60天跌超30% → 抄底陷阱, 零分
    if ret_60d < -20:
        return 5.0              # 60天跌超20% → 基本没戏
    if ret_60d < -10:
        ret_20d = ret_20d * 0.5  # 60天仍跌超10% → 短期动量打对折

    # 收益率
    score_ret = min(max(ret_20d, -10), 30) / 30 * 60  # -10%到30%映射到0-60分

    # 稳定性：10日收益与20日收益的比值越接近0.5越好（稳步涨）
    if ret_20d > 0 and ret_10d > 0:
        ratio = ret_10d / ret_20d if ret_20d > 0.1 else 1.0
        stability = max(0, 1 - abs(ratio - 0.5)) * 40
    elif ret_20d > 0 and ret_10d < 0:
        stability = 10  # 最近在回调
    else:
        stability = 0   # 整体在跌

    return score_ret + stability


def score_volume_quality(df: pd.DataFrame) -> float:
    """
    量价配合得分
    上涨放量、下跌缩量 = 好
    上涨缩量、下跌放量 = 差
    """
    if len(df) < 20:
        return 0.0

    recent = df.tail(20)
    up_days = recent[recent["Close"] > recent["Open"]]
    down_days = recent[recent["Close"] < recent["Open"]]

    if len(up_days) < 2 or len(down_days) < 2:
        return 50.0

    avg_vol_up = up_days["Volume"].mean()
    avg_vol_down = down_days["Volume"].mean()
    avg_vol_all = recent["Volume"].mean()

    if avg_vol_all < 1:
        return 0.0

    # 涨日放量比例
    vol_ratio = avg_vol_up / max(avg_vol_down, 1)
    score = min(vol_ratio / 2.0, 1.0) * 60  # 最高60分

    # 近期成交量是否在放大
    last5_vol = recent.tail(5)["Volume"].mean()
    prev5_vol = recent.tail(10).head(5)["Volume"].mean()
    if prev5_vol > 0 and last5_vol > prev5_vol:
        score += 40
    elif prev5_vol > 0:
        score += max(0, (last5_vol / prev5_vol)) * 40

    return min(score, 100)


def score_relative_strength(df: pd.DataFrame, benchmark_ret: float = 0.0) -> float:
    """
    相对强度得分 — 跑赢基准的能力
    如果没有基准数据，则用绝对强度替代
    """
    close = df["Close"]
    if len(close) < 20:
        return 0.0

    ret_20d = (close.iloc[-1] / close.iloc[-20] - 1) * 100
    excess = ret_20d - benchmark_ret

    # 超额收益映射到分数
    score = 50 + excess * 5  # 0%超额=50分, +10%=100分, -10%=0分
    return max(0, min(100, score))


def score_pullback_setup(df: pd.DataFrame) -> float:
    """
    回踩确认得分 — 只在上升趋势中识别回踩买点
    核心原则: MA20必须向上倾斜, 否则"回踩均线"是"阴跌磨底", 不是买点
    """
    last = df.iloc[-1]
    close = last["Close"]
    ma20 = last.get("MA20", np.nan)
    ma60 = last.get("MA60", np.nan)

    if pd.isna(ma20) or pd.isna(ma60) or ma20 <= 0:
        return 0.0

    # 致命过滤: MA20必须上行, 否则回踩毫无意义
    slope_ma20 = _ma_slope(df["MA20"], 10)
    if slope_ma20 < 0:
        return 0.0  # MA20在下滑 → 这是阴跌, 不是回踩

    # 偏离MA20的幅度
    deviation = (close - ma20) / ma20 * 100

    # 最佳区间：价格略低于MA20 (-3%到+1%), 即"回踩到均线附近"
    if -3 <= deviation <= 1:
        score = 100
    elif 1 < deviation <= 3:
        score = 85
    elif 3 < deviation <= 5:
        score = 60
    elif -5 <= deviation < -3:
        score = 70
    elif deviation > 5:
        score = max(0, 100 - (deviation - 5) * 5)
    else:
        score = max(0, 100 + (deviation + 5) * 5)

    # MA20斜率越陡, 回踩越可靠 (强趋势中的回调是好买点)
    if slope_ma20 > 15:
        score = min(100, score * 1.2)
    elif slope_ma20 > 8:
        score = min(100, score * 1.1)

    # 价格必须在MA60上方 (基本趋势过滤)
    if close < ma60:
        score *= 0.3

    return score


def score_volatility_fit(df: pd.DataFrame) -> float:
    """
    波动率适中得分
    太高 = 风险大，太低 = 没活力
    """
    if len(df) < 20:
        return 0.0

    last = df.iloc[-1]
    atr = last.get("ATR14", np.nan)
    close = last["Close"]
    if pd.isna(atr) or close <= 0:
        return 0.0

    atr_pct = (atr / close) * 100  # ATR占价格百分比

    # 最佳区间：2%~5% (A股正常波动)
    if 2 <= atr_pct <= 5:
        return 100
    elif 1.5 <= atr_pct < 2 or 5 < atr_pct <= 7:
        return 75
    elif 1 <= atr_pct < 1.5 or 7 < atr_pct <= 10:
        return 50
    else:
        return 20


def rank_stocks(
    stock_data: dict, benchmark_ret: float = 0.0
) -> pd.DataFrame:
    """
    对所有股票进行综合评分和排名

    Args:
        stock_data: {symbol: DataFrame} 批量获取的股票数据
        benchmark_ret: 基准指数同期收益率

    Returns:
        DataFrame 按综合得分降序排列，包含所有因子得分
    """
    if not stock_data:
        return pd.DataFrame()

    rows = []
    for sym, df in stock_data.items():
        try:
            df_indicators = compute_factors(df)

            last = df_indicators.iloc[-1]
            close = last["Close"]
            avg_vol = df_indicators["Vol_MA20"].iloc[-1]

            # ======== 前置过滤 (三道筛子) ========

            # 筛子0: 基础生存
            if pd.isna(close) or close < MIN_PRICE:
                continue
            if pd.notna(avg_vol) and avg_vol < MIN_AVG_VOLUME:
                continue

            # 筛子1: 成交活跃度 — 日均成交额 >= 3千万
            daily_value = (df_indicators["Volume"] * df_indicators["Close"]).rolling(20).mean().iloc[-1]
            if pd.notna(daily_value) and daily_value < MIN_DAILY_VALUE:
                continue

            # 筛子2: 波动率适中 — ATR%在1.5%~7%之间
            atr14 = last.get("ATR14", np.nan)
            if pd.notna(atr14) and atr14 > 0:
                atr_pct = atr14 / close * 100
                if atr_pct < MIN_ATR_PCT or atr_pct > MAX_ATR_PCT:
                    continue

            # 筛子3: 趋势方向 — MA60不能明显下行
            ma60 = last.get("MA60", np.nan)
            slope_ma60 = _ma_slope(df_indicators["MA60"], 10)
            if pd.notna(ma60) and ma60 > 0:
                # 价格深跌(低于MA60超10%) → 淘汰
                if close < ma60 * 0.90:
                    continue
                # MA60斜率 < -2 (年化-2%) → 阴跌股, 淘汰
                if slope_ma60 < MIN_MA60_SLOPE:
                    continue
                # MA60下行 + 价格在MA60下方 → 双重确认阴跌, 淘汰
                if slope_ma60 < 0 and close < ma60:
                    continue

            # 计算各因子得分
            s_trend = score_trend_alignment(df_indicators)
            s_momentum = score_momentum(df_indicators)
            s_volume = score_volume_quality(df_indicators)
            s_rs = score_relative_strength(df_indicators, benchmark_ret)
            s_pullback = score_pullback_setup(df_indicators)
            s_vol = score_volatility_fit(df_indicators)

            # 加权综合得分
            w = FACTOR_WEIGHTS
            total_w = sum(w.values())
            composite = (
                s_trend * w["trend_alignment"]
                + s_momentum * w["momentum"]
                + s_volume * w["volume_quality"]
                + s_rs * w["relative_strength"]
                + s_pullback * w["pullback_setup"]
                + s_vol * w["volatility_fit"]
            ) / total_w

            rows.append(
                {
                    "股票代码": sym,
                    "综合得分": round(composite, 1),
                    "趋势得分": round(s_trend, 1),
                    "动量得分": round(s_momentum, 1),
                    "量价得分": round(s_volume, 1),
                    "相对强度": round(s_rs, 1),
                    "回踩得分": round(s_pullback, 1),
                    "波动得分": round(s_vol, 1),
                    "现价": round(close, 2),
                    "MA20": round(last.get("MA20", 0), 2),
                    "MA60": round(last.get("MA60", 0), 2),
                }
            )
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    df_rank = pd.DataFrame(rows)
    df_rank = df_rank.sort_values("综合得分", ascending=False).reset_index(drop=True)
    df_rank.index = df_rank.index + 1
    df_rank.index.name = "排名"
    return df_rank
