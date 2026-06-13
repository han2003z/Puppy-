"""
市场状态检测模块 — 判断当前适合趋势跟踪还是均值回归
核心理念: A股在不同市场环境下, 因子的有效性完全不同
- 趋势市中追涨因子有效 (momentum works)
- 震荡市中反转因子有效 (mean-reversion works)
- 熊市中空仓防守 (cash is a position)
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple


def detect_regime(
    stock_dfs: dict,
    date,
    index_df: pd.DataFrame = None,
) -> Dict[str, float]:
    """
    检测当前市场状态, 返回各策略的权重分配

    使用5个维度综合判断:
    1. 市场宽度 (breadth) — 多少股票在MA20/MA60上方
    2. 趋势强度 (trend_strength) — 指数的方向和力度
    3. 波动率水平 (vol_regime) — 高波/低波环境
    4. 个股相关性 (correlation) — 同涨同跌 vs 分化
    5. 反转效应 (reversal_effect) — 近期反转因子的表现

    Returns:
        {
            'trend_weight': 0.0~1.0,    # 趋势策略权重
            'reversal_weight': 0.0~1.0,  # 反转策略权重
            'defense_level': 0.0~1.0,    # 防御等级 (0=满仓, 1=空仓)
            'breadth': float,            # 市场宽度
            'trend_strength': float,     # 趋势强度
            'vol_regime': str,           # 波动率环境
            'regime_label': str,         # 状态标签
        }
    """
    # ===== 1. 市场宽度 =====
    breadth = _compute_breadth(stock_dfs, date)

    # ===== 2. 趋势强度 =====
    trend_strength = _compute_trend_strength(stock_dfs, date, index_df)

    # ===== 3. 波动率环境 =====
    vol_regime, vol_level = _compute_vol_regime(stock_dfs, date)

    # ===== 4. 个股相关性 =====
    avg_corr = _compute_correlation(stock_dfs, date)

    # ===== 5. 反转效应 =====
    reversal_score = _compute_reversal_effect(stock_dfs, date)

    # ===== 综合判断 =====
    # 基础权重由市场宽度和趋势强度决定
    trend_score = 0.0

    # 宽度贡献: 宽度>0.55加趋势分, <0.35加反转分
    if breadth > 0.65:
        trend_score += 0.4
    elif breadth > 0.55:
        trend_score += 0.25
    elif breadth < 0.30:
        trend_score -= 0.3
    elif breadth < 0.40:
        trend_score -= 0.15

    # 趋势强度贡献
    if trend_strength > 0.6:
        trend_score += 0.35
    elif trend_strength > 0.3:
        trend_score += 0.2
    elif trend_strength < -0.3:
        trend_score -= 0.3

    # 高波动 → 不利于趋势跟踪 (假突破多)
    if vol_level > 0.7:
        trend_score -= 0.1
    elif vol_level < 0.3:
        trend_score += 0.1

    # 高相关性 → 有利于趋势跟踪
    if avg_corr > 0.5:
        trend_score += 0.15
    elif avg_corr < 0.25:
        trend_score -= 0.15

    # 反转效应强 → 均值回归更有效
    if reversal_score > 0.6:
        trend_score -= 0.15

    # 映射到0-1
    trend_weight = max(0.0, min(1.0, 0.5 + trend_score))
    reversal_weight = 1.0 - trend_weight

    # ===== 防御等级 =====
    defense_level = 0.0  # 默认满仓

    # 熊市信号: 宽度<25% + 趋势强度<-0.5
    if breadth < 0.25 and trend_strength < -0.3:
        defense_level = 1.0  # 全空仓
    elif breadth < 0.30 and trend_strength < -0.2:
        defense_level = 0.7  # 70%现金
    elif breadth < 0.35:
        defense_level = 0.4  # 40%现金
    elif breadth < 0.45 and trend_strength < 0:
        defense_level = 0.25  # 25%现金

    # 极端高波动 → 减仓
    if vol_level > 0.85:
        defense_level = max(defense_level, 0.5)

    # ===== 状态标签 =====
    if defense_level >= 0.7:
        regime_label = "防御(空仓)"
    elif trend_weight > 0.7:
        regime_label = "强趋势市"
    elif trend_weight > 0.55:
        regime_label = "弱趋势市"
    elif reversal_weight > 0.7:
        regime_label = "强震荡市"
    elif reversal_weight > 0.55:
        regime_label = "弱震荡市"
    else:
        regime_label = "中性"

    return {
        "trend_weight": round(trend_weight, 2),
        "reversal_weight": round(reversal_weight, 2),
        "defense_level": round(defense_level, 2),
        "breadth": round(breadth, 3),
        "trend_strength": round(trend_strength, 3),
        "vol_regime": vol_regime,
        "avg_correlation": round(avg_corr, 3),
        "reversal_score": round(reversal_score, 3),
        "regime_label": regime_label,
    }


def _compute_breadth(stock_dfs: dict, date) -> float:
    """市场宽度: 多少比例股票在MA20/MA60上方"""
    above_ma20 = 0
    above_ma60 = 0
    total = 0

    for df in stock_dfs.values():
        if date not in df.index:
            continue
        i = df.index.get_loc(date)
        if i < 60:
            continue

        px = df["Close"].iloc[i]
        ma20 = df["Close"].iloc[max(0, i - 19):i + 1].mean()
        ma60 = df["Close"].iloc[max(0, i - 59):i + 1].mean()

        if pd.notna(px) and pd.notna(ma20) and ma20 > 0:
            total += 1
            if px > ma20:
                above_ma20 += 1
            if px > ma60:
                above_ma60 += 1

    if total < 10:
        return 0.5  # 数据不足, 默认中性

    # 综合MA20和MA60的宽度
    breadth_20 = above_ma20 / total
    breadth_60 = above_ma60 / total
    return breadth_20 * 0.6 + breadth_60 * 0.4


def _compute_trend_strength(
    stock_dfs: dict, date, index_df: pd.DataFrame = None
) -> float:
    """
    趋势强度: 综合指数动量和均线排列
    返回 -1.0 到 1.0 的得分
    """
    # 方法: 取所有在MA20上方的股票的MA20斜率中位数
    slopes = []
    for df in stock_dfs.values():
        if date not in df.index:
            continue
        i = df.index.get_loc(date)
        if i < 30:
            continue

        close = df["Close"]
        px = close.iloc[i]
        ma20_vals = close.iloc[max(0, i - 19):i + 1]
        ma20 = ma20_vals.mean()

        if pd.notna(px) and pd.notna(ma20) and ma20 > 0 and px > ma20:
            # 计算MA20的10日斜率
            if i >= 30:
                ma20_10d_ago = close.iloc[i - 10:i - 9].mean() if i >= 10 else ma20_vals.iloc[0]
                if ma20_10d_ago > 0:
                    slope = (ma20 - ma20_10d_ago) / ma20_10d_ago * 100
                    slopes.append(slope)

    if not slopes:
        return 0.0

    median_slope = np.median(slopes)
    # 映射: slope 0~10% → 0~0.8, slope > 10% → 0.8~1.0
    strength = np.tanh(median_slope / 5.0)  # tanh映射到[-1, 1]
    return float(strength)


def _compute_vol_regime(stock_dfs: dict, date) -> Tuple[str, float]:
    """波动率环境: 当前波动率在历史上的分位数"""
    atr_pcts = []
    for df in stock_dfs.values():
        if date not in df.index:
            continue
        i = df.index.get_loc(date)
        if i < 20:
            continue

        close = df["Close"].iloc[i]
        # 简易ATR14
        h = df["High"].iloc[max(0, i - 13):i + 1]
        l = df["Low"].iloc[max(0, i - 13):i + 1]
        c_prev = df["Close"].shift(1).iloc[max(0, i - 13):i + 1]
        tr = np.maximum(h - l, np.maximum(abs(h - c_prev), abs(l - c_prev)))
        atr14 = tr.mean()
        if pd.notna(atr14) and atr14 > 0 and close > 0:
            atr_pcts.append(atr14 / close * 100)

    if not atr_pcts:
        return "normal", 0.5

    current_atr = np.median(atr_pcts)

    # ATR%分位判断 (A股经验值)
    if current_atr < 1.5:
        vol_regime = "low"
        vol_level = 0.1
    elif current_atr < 2.5:
        vol_regime = "normal_low"
        vol_level = 0.3
    elif current_atr < 4.5:
        vol_regime = "normal"
        vol_level = 0.5
    elif current_atr < 6.5:
        vol_regime = "high"
        vol_level = 0.7
    else:
        vol_regime = "extreme"
        vol_level = 0.9

    return vol_regime, vol_level


def _compute_correlation(stock_dfs: dict, date) -> float:
    """个股间平均相关性: 高=同涨同跌(趋势市), 低=分化(震荡市)"""
    returns_list = []
    for df in stock_dfs.values():
        if date not in df.index:
            continue
        i = df.index.get_loc(date)
        if i < 20:
            continue
        rets = df["Close"].pct_change().iloc[max(0, i - 19):i + 1].dropna()
        if len(rets) >= 15:
            returns_list.append(rets.values[-15:])

    if len(returns_list) < 15:
        return 0.3  # 默认中等

    # 取最近15天收益, 计算平均相关系数
    ret_matrix = np.array(returns_list)  # shape: (n_stocks, 15)
    if ret_matrix.shape[0] < 10:
        return 0.3

    corr_matrix = np.corrcoef(ret_matrix)
    # 取上三角平均
    n = corr_matrix.shape[0]
    if n <= 1:
        return 0.3
    upper_tri = corr_matrix[np.triu_indices(n, k=1)]
    avg_corr = np.nanmean(upper_tri)
    return max(-1.0, min(1.0, float(avg_corr)))


def _compute_reversal_effect(stock_dfs: dict, date) -> float:
    """
    反转效应强度: 近期跌的股票是否在反弹
    高值 = 反转效应强 = 适合均值回归
    """
    rev_scores = []
    for df in stock_dfs.values():
        if date not in df.index:
            continue
        i = df.index.get_loc(date)
        if i < 25:
            continue

        close = df["Close"]
        ret_prev_5d = (close.iloc[i - 5] / close.iloc[i - 10] - 1) if i >= 10 else 0
        ret_next_5d = (close.iloc[i] / close.iloc[i - 5] - 1) if i >= 5 else 0

        # 如果前5天跌了(-)而近5天涨了(+), 说明反转效应起作用
        if ret_prev_5d < -0.02 and ret_next_5d > 0.01:
            rev_scores.append(1.0)
        elif ret_prev_5d < -0.01 and ret_next_5d > 0:
            rev_scores.append(0.7)
        elif ret_prev_5d > 0.03 and ret_next_5d > 0:
            rev_scores.append(0.0)  # 趋势延续
        elif ret_prev_5d > 0.02 and ret_next_5d < 0:
            rev_scores.append(0.5)  # 趋势反转
        else:
            rev_scores.append(0.4)

    if not rev_scores:
        return 0.5

    return float(np.mean(rev_scores))


def compute_regime_timeseries(
    stock_dfs: dict, dates: list
) -> pd.DataFrame:
    """
    计算一段时间内的市场状态时间序列
    用于回测中的自适应切换
    """
    records = []
    for dt in dates:
        try:
            regime = detect_regime(stock_dfs, dt)
            regime["date"] = dt
            records.append(regime)
        except Exception:
            continue

    return pd.DataFrame(records)


if __name__ == "__main__":
    import datetime
    from data_fetcher import get_batch
    from config import STOCK_POOL

    today = datetime.date.today()
    start = (today - datetime.timedelta(days=500)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    print("Loading data for regime detection...")
    stock_data = get_batch(STOCK_POOL[:100], start, end, min_data_days=60)
    print(f"Loaded {len(stock_data)} stocks")

    if stock_data:
        latest_date = max(df.index[-1] for df in stock_data.values())
        regime = detect_regime(stock_data, latest_date)
        print(f"\nRegime on {latest_date.date()}:")
        for k, v in regime.items():
            print(f"  {k}: {v}")
