"""
策略引擎 V3 — 自适应集成策略
根据市场状态动态切换趋势跟踪(V1)和均值回归(V2)
+ Kelly仓位管理 + 波动率目标控制
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from stock_screener import (
    compute_factors, score_trend_alignment, score_momentum,
    score_volume_quality, score_relative_strength, score_pullback_setup,
    score_volatility_fit,
)
from strategy_v2 import compute_all_factors, DEFAULT_WEIGHTS as V2_WEIGHTS
from market_regime import detect_regime


# ============================================================
# V1因子权重 (趋势跟踪)
# ============================================================
V1_WEIGHTS = {
    "trend_alignment": 0.30,
    "momentum": 0.25,
    "volume_quality": 0.15,
    "relative_strength": 0.12,
    "pullback_setup": 0.10,
    "volatility_fit": 0.08,
}


def score_stock_v1(df: pd.DataFrame) -> float:
    """趋势跟踪评分 (V1逻辑, 0-100)"""
    df_indicators = compute_factors(df)
    scores = {
        "trend_alignment": score_trend_alignment(df_indicators),
        "momentum": score_momentum(df_indicators),
        "volume_quality": score_volume_quality(df_indicators),
        "relative_strength": score_relative_strength(df_indicators),
        "pullback_setup": score_pullback_setup(df_indicators),
        "volatility_fit": score_volatility_fit(df_indicators),
    }
    tw = sum(V1_WEIGHTS.values())
    composite = sum(scores[k] * V1_WEIGHTS[k] for k in V1_WEIGHTS) / tw
    return round(composite, 2)


def score_stock_v2(df: pd.DataFrame, factor_weights: dict = None) -> float:
    """均值回归评分 (V2逻辑, Z-score)"""
    from strategy_v2 import compute_composite
    if factor_weights is None:
        factor_weights = V2_WEIGHTS
    df_f = compute_all_factors(df)
    return round(compute_composite(df_f, factor_weights).iloc[-1], 4)


def ensemble_score(
    df: pd.DataFrame,
    regime: dict,
    benchmark_ret: float = 0.0,
) -> float:
    """
    集成评分 — 根据市场状态混合V1和V2得分

    V1得分: 0-100 (越高越好)
    V2得分: Z-score (通常-3到+3)
    """
    s_v1 = score_stock_v1(df)
    s_v2 = score_stock_v2(df)

    # 将V1映射到Z-score空间以便混合
    # V1得分50→Z=0, V1得分100→Z=2.5
    s_v1_z = (s_v1 - 50) / 20.0

    # 混合
    tw = regime["trend_weight"]
    rw = regime["reversal_weight"]
    ensemble_z = s_v1_z * tw + s_v2 * rw

    return round(ensemble_z, 4)


def kelly_position_size(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    max_position_pct: float = 0.20,
    kelly_fraction: float = 0.33,
) -> float:
    """
    Kelly公式计算最优仓位比例

    f* = (p * W - (1-p) * L) / (W * L)
    其中 p=胜率, W=平均盈利%, L=平均亏损%(取绝对值)

    实际使用半Kelly (更稳健)
    """
    if avg_win <= 0 or avg_loss <= 0:
        return 0.05  # 默认5%

    win_rate = max(0.1, min(0.9, win_rate))
    avg_win_pct = avg_win / 100.0
    avg_loss_pct = abs(avg_loss) / 100.0

    if avg_loss_pct < 0.001:
        return 0.05

    # Kelly 公式
    kelly_f = (win_rate * avg_win_pct - (1 - win_rate) * avg_loss_pct) / (
        avg_win_pct * avg_loss_pct
    )

    # 约束
    kelly_f = max(0.02, min(kelly_f, max_position_pct))

    return round(kelly_f * kelly_fraction, 4)


def volatility_target_position(
    df: pd.DataFrame,
    base_allocation: float,
    target_vol: float = 0.15,
    max_leverage: float = 1.0,
) -> float:
    """
    波动率目标仓位调整

    如果近期波动率高 → 减仓
    如果近期波动率低 → 可适度加仓(不超过1倍)
    """
    if len(df) < 20:
        return base_allocation

    returns = df["Close"].pct_change().dropna().tail(20)
    if len(returns) < 10:
        return base_allocation

    annual_vol = returns.std() * np.sqrt(252)
    if annual_vol <= 0:
        return base_allocation

    # 调整系数: target_vol / actual_vol
    adj = target_vol / annual_vol
    adj = max(0.2, min(adj, max_leverage))

    return round(base_allocation * adj, 4)


def rank_stocks_v3(
    stock_data: dict,
    regime: dict = None,
    max_positions: int = 10,
    min_price: float = 3.0,
    min_daily_value: float = 30_000_000,
    min_atr_pct: float = 1.5,
    max_atr_pct: float = 7.0,
) -> pd.DataFrame:
    """
    V3选股排名 — 自适应集成策略

    前置过滤 → 集成评分 → 排名
    """
    if regime is None:
        regime = {
            "trend_weight": 0.5,
            "reversal_weight": 0.5,
            "defense_level": 0.0,
        }

    rows = []
    for sym, df in stock_data.items():
        try:
            # 基础数据检查
            if len(df) < 60:
                continue

            last = df.iloc[-1]
            close = last["Close"]
            if pd.isna(close) or close < min_price:
                continue

            # 成交额过滤
            avg_vol = df["Volume"].rolling(20).mean().iloc[-1]
            daily_value = avg_vol * close
            if pd.notna(daily_value) and daily_value < min_daily_value:
                continue

            # ATR过滤
            h = df["High"].tail(14)
            l = df["Low"].tail(14)
            c_prev = df["Close"].shift(1).tail(14)
            tr = np.maximum(h.values - l.values,
                           np.maximum(abs(h.values - c_prev.values),
                                     abs(l.values - c_prev.values)))
            atr14 = tr.mean()
            if atr14 > 0:
                atr_pct = atr14 / close * 100
                if atr_pct < min_atr_pct or atr_pct > max_atr_pct:
                    continue

            # MA60基本过滤
            ma60 = df["Close"].rolling(60).mean().iloc[-1]
            if pd.notna(ma60) and ma60 > 0 and close < ma60 * 0.85:
                continue

            # 集成评分
            ensemble_z = ensemble_score(df, regime)

            # V1/V2分项得分
            s_v1 = score_stock_v1(df)
            s_v2 = score_stock_v2(df)

            rows.append({
                "股票代码": sym,
                "综合得分": ensemble_z,
                "V1趋势得分": s_v1,
                "V2反转得分": round(s_v2, 4),
                "现价": round(close, 2),
                "MA20": round(df["Close"].rolling(20).mean().iloc[-1], 2),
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


def compute_portfolio_weights(
    selected_stocks: list,
    stock_data: dict,
    regime: dict,
    total_capital: float,
    trade_stats: dict = None,
) -> Dict[str, dict]:
    """
    计算组合权重 — Kelly + 波动率目标 + 防御等级

    Args:
        selected_stocks: [(sym, ensemble_score, price), ...]
        stock_data: {sym: df}
        regime: 市场状态
        total_capital: 总资金
        trade_stats: 历史交易统计 (用于Kelly)

    Returns:
        {sym: {shares, allocation_pct, entry_price}}
    """
    if trade_stats is None:
        trade_stats = {"win_rate": 0.55, "avg_win": 5.0, "avg_loss": -4.0}

    # Kelly仓位
    base_allocation_pct = kelly_position_size(
        trade_stats["win_rate"],
        trade_stats["avg_win"],
        abs(trade_stats["avg_loss"]),
    )

    # 防御等级调整
    defense = regime.get("defense_level", 0)
    base_allocation_pct *= (1 - defense)

    # 给每只股票分配仓位
    n_stocks = len(selected_stocks)
    if n_stocks == 0:
        return {}

    # 基础每只股票分配比例 (总仓位/n)
    per_stock_pct = base_allocation_pct / n_stocks

    # 波动率调整
    allocations = []
    total_adj_pct = 0
    for sym, score, price in selected_stocks:
        if sym not in stock_data:
            continue
        df = stock_data[sym]
        adj_pct = volatility_target_position(df, per_stock_pct)
        allocations.append((sym, score, price, adj_pct))
        total_adj_pct += adj_pct

    if not allocations or total_adj_pct <= 0:
        return {}

    # 归一化(不超过总仓位上限)
    scale = min(1.0, base_allocation_pct / total_adj_pct) if total_adj_pct > 0 else 1.0

    portfolio = {}
    for sym, score, price, adj_pct in allocations:
        final_pct = adj_pct * scale
        allocation_amount = total_capital * final_pct
        shares = int(allocation_amount / price / 100) * 100  # 整手
        if shares >= 100:
            portfolio[sym] = {
                "shares": shares,
                "allocation_pct": round(final_pct * 100, 2),
                "entry_price": price,
                "score": score,
            }

    return portfolio


if __name__ == "__main__":
    import datetime
    from data_fetcher import get_batch
    from config import STOCK_POOL

    today = datetime.date.today()
    start = (today - datetime.timedelta(days=500)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    print("Loading data...")
    stock_data = get_batch(STOCK_POOL[:100], start, end, min_data_days=60)
    print(f"Valid stocks: {len(stock_data)}")

    if stock_data:
        latest_date = max(df.index[-1] for df in stock_data.values())
        regime = detect_regime(stock_data, latest_date)
        print(f"\nRegime: {regime['regime_label']}")
        print(f"  Trend weight: {regime['trend_weight']}, "
              f"Reversal weight: {regime['reversal_weight']}")
        print(f"  Defense level: {regime['defense_level']}")

        rank_df = rank_stocks_v3(stock_data, regime)
        if not rank_df.empty:
            print(f"\nTop 10 picks:")
            print(rank_df.head(10).to_string())
