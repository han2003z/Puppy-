"""
因子IC分析 — 真正的量化起点
对每个因子计算 Rank IC (Spearman 相关系数), 检验预测能力
只保留 IC 显著的因子, 用 ICIR 确定权重
"""
import sys
import datetime
import numpy as np
import pandas as pd
from scipy import stats
from config import STOCK_POOL, FACTOR_WEIGHTS
from data_fetcher import get_daily, get_batch
from stock_screener import (
    compute_factors, score_trend_alignment, score_momentum,
    score_volume_quality, score_relative_strength, score_pullback_setup,
    score_volatility_fit,
)

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

FACTOR_FUNCTIONS = {
    "趋势排列": score_trend_alignment,
    "动量强度": score_momentum,
    "量价配合": score_volume_quality,
    "相对强度": score_relative_strength,
    "回踩确认": score_pullback_setup,
    "波动适中": score_volatility_fit,
}


def compute_weekly_scores(df: pd.DataFrame) -> pd.DataFrame:
    """对一只股票, 每周计算一次因子得分和未来一周收益 (无未来数据泄露)"""
    df = compute_factors(df)
    if len(df) < 80:
        return pd.DataFrame()

    records = []
    # 取所有周五(t+5)作为调仓日, 确保至少有5天后数据
    for i in range(60, len(df) - 5):
        dt = df.index[i]
        hist = df.iloc[:i + 1]  # 只用截止当天的数据

        scores = {}
        for name, func in FACTOR_FUNCTIONS.items():
            try:
                scores[name] = func(hist)
            except Exception:
                scores[name] = np.nan

        # 综合得分 (当前权重)
        w = FACTOR_WEIGHTS
        tw = sum(w.values())
        name_to_key = {
            "趋势排列": "trend_alignment",
            "动量强度": "momentum",
            "量价配合": "volume_quality",
            "相对强度": "relative_strength",
            "回踩确认": "pullback_setup",
            "波动适中": "volatility_fit",
        }
        composite = sum(
            scores[name] * w[name_to_key[name]] / tw
            for name in FACTOR_FUNCTIONS
            if not np.isnan(scores[name])
        )

        # 前向5日收益 (未来数据 - 仅用于计算IC)
        future_close = df["Close"].iloc[i + 5]
        current_close = df["Close"].iloc[i]
        fwd_ret = (future_close / current_close - 1) * 100

        record = {
            "日期": dt,
            "综合得分": composite,
            "前向5日收益": fwd_ret,
        }
        record.update(scores)
        records.append(record)

    return pd.DataFrame(records)


def analyze_ic(pool_size: int = 200, lookback_days: int = 500):
    """
    主分析函数
    1. 批量获取股票数据
    2. 计算每周因子得分和未来收益
    3. 计算 Rank IC
    """
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=lookback_days)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    symbols = STOCK_POOL[:pool_size]
    print(f"[IC分析] 股票池: {len(symbols)} 只, 数据范围: {start} ~ {end}")
    print(f"[IC分析] 正在获取数据...")

    stock_data = get_batch(symbols, start, end, min_data_days=80)
    print(f"[IC分析] 有效股票: {len(stock_data)}")

    # 对每只股票计算周度因子得分
    all_records = []
    for i, (sym, df) in enumerate(stock_data.items()):
        weekly = compute_weekly_scores(df)
        if not weekly.empty:
            weekly["股票代码"] = sym
            all_records.append(weekly)
        if (i + 1) % 50 == 0:
            print(f"  进度: {i + 1}/{len(stock_data)}")

    if not all_records:
        print("[IC分析] 无有效数据")
        return

    combined = pd.concat(all_records, ignore_index=True)
    print(f"[IC分析] 总样本点: {len(combined)}")

    # ============ Rank IC 计算 ============
    factor_names = list(FACTOR_FUNCTIONS.keys()) + ["综合得分"]
    ic_results = {}

    print("\n" + "=" * 75)
    print("  RANK IC 分析结果 (Spearman 相关系数 × 前向5日收益)")
    print("=" * 75)
    print(f"  {'因子':<12} {'IC均值':>8} {'IC标准差':>8} {'ICIR':>8} {'胜率':>8} {'评价':>10}")
    print("-" * 65)

    for fname in factor_names:
        valid = combined.dropna(subset=[fname, "前向5日收益"])
        if len(valid) < 30:
            continue

        # 按日期分组计算 cross-sectional Rank IC
        ic_list = []
        for dt, grp in valid.groupby("日期"):
            if len(grp) < 10:
                continue
            ic, _ = stats.spearmanr(grp[fname], grp["前向5日收益"])
            if not np.isnan(ic):
                ic_list.append(ic)

        if not ic_list:
            continue

        ic_mean = np.mean(ic_list)
        ic_std = np.std(ic_list, ddof=1)
        icir = ic_mean / ic_std if ic_std > 0 else 0
        hit_rate = sum(1 for x in ic_list if x > 0) / len(ic_list) * 100

        if icir > 0.5:
            rating = "强有效"
        elif icir > 0.2:
            rating = "有效"
        elif icir > 0.0:
            rating = "弱有效"
        else:
            rating = "无效"

        ic_results[fname] = {
            "ic_mean": ic_mean, "ic_std": ic_std, "icir": icir,
            "hit_rate": hit_rate, "n_periods": len(ic_list),
        }

        print(f"  {fname:<12} {ic_mean:>+8.4f} {ic_std:>8.4f} {icir:>+8.3f} {hit_rate:>7.1f}% {rating:>10}")

    # ============ ICIR 权重建议 ============
    print("\n" + "=" * 75)
    print("  权重建议 (基于ICIR — 负ICIR的因子应移除)")
    print("=" * 75)

    positive_icir = {k: v for k, v in ic_results.items()
                     if v["icir"] > 0 and k != "综合得分"}

    if positive_icir:
        total_icir = sum(v["icir"] for v in positive_icir.values())
        print(f"  {'因子':<12} {'ICIR':>8} {'建议权重':>10}")
        print("-" * 35)
        for name, info in sorted(positive_icir.items(), key=lambda x: -x[1]["icir"]):
            suggested_weight = info["icir"] / total_icir * 100
            print(f"  {name:<12} {info['icir']:>+8.3f} {suggested_weight:>9.1f}%")

    # ============ 综合得分 IC ============
    if "综合得分" in ic_results:
        info = ic_results["综合得分"]
        print(f"\n[综合得分评价] IC={info['ic_mean']:.4f} ICIR={info['icir']:.3f}")
        if info["icir"] > 0.3:
            print("  综合得分具有预测能力, 因子体系可用")
        elif info["icir"] > 0:
            print("  综合得分有微弱的预测能力, 需优化权重")
        else:
            print("  综合得分无预测能力, 因子体系需要重构")

    # ============ 分位数回测 ============
    print("\n" + "=" * 75)
    print("  分位数分组收益 (Top组 vs Bottom组)")
    print("=" * 75)

    score_col = "综合得分"
    valid = combined.dropna(subset=[score_col, "前向5日收益"])
    valid["分位"] = valid.groupby("日期")[score_col].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates="drop")
    )

    for q in [4, 3, 2, 1, 0]:
        grp = valid[valid["分位"] == q]
        if len(grp) > 0:
            avg_ret = grp["前向5日收益"].mean()
            print(f"  Q{q + 1} (Top)" if q == 4 else f"  Q{q + 1}" if q > 0 else f"  Q{q + 1} (Bottom)",
                  f": 平均5日收益 = {avg_ret:+.3f}%  N={len(grp)}")

    return ic_results, combined


if __name__ == "__main__":
    analyze_ic(pool_size=200)
