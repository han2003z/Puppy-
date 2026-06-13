"""
因子挖掘器 — 系统性测试20+候选因子, 保留IC显著的
核心理念: A股周频以均值回归为主, 不做趋势跟随
"""
import sys
import datetime
import numpy as np
import pandas as pd
from scipy import stats
from config import STOCK_POOL
from data_fetcher import get_batch
from stock_screener import compute_factors

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def compute_candidate_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    从OHLCV计算20+候选因子
    所有因子方向: 高分 → 预期未来收益高
    """
    out = df.copy()
    c = out["Close"]
    h = out["High"]
    l = out["Low"]
    v = out["Volume"]
    o = out["Open"]

    # ---- 均线 ----
    out["MA5"] = c.rolling(5).mean()
    out["MA10"] = c.rolling(10).mean()
    out["MA20"] = c.rolling(20).mean()
    out["MA60"] = c.rolling(60).mean()

    # ---- ATR ----
    tr = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1))))
    out["ATR14"] = tr.rolling(14).mean()

    # ==================================================================
    # 因子组1: 均值回归 (Mean Reversion)
    # ==================================================================

    # F1: 5日反转 — 短期跌了才买
    out["F1_rev_5d"] = -(c.pct_change(5) * 100)  # 正=跌了

    # F2: 10日反转
    out["F2_rev_10d"] = -(c.pct_change(10) * 100)

    # F3: 20日反转 — 核心因子, -5%到-15%最优
    ret20 = c.pct_change(20) * 100
    out["F3_rev_20d"] = -ret20
    # 惩罚极端值: 跌超25%=接飞刀, 涨超15%=追高
    out.loc[ret20 < -25, "F3_rev_20d"] = out["F3_rev_20d"] * 0.3
    out.loc[ret20 > 15, "F3_rev_20d"] = out["F3_rev_20d"] * 0.3

    # F4: 相对20日高点距离 — 跌离高点越多越好(均值回归)
    high20 = c.rolling(20).max()
    out["F4_hh_distance"] = -(c / high20 - 1) * 100  # 正=远离高点

    # F5: RSI 30 — 超卖程度
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    out["F5_rsi_oversold"] = 100 - rsi  # 正=超卖

    # ==================================================================
    # 因子组2: 波动收敛 (Volatility Contraction)
    # ==================================================================

    # F6: ATR收缩率 — ATR在缩小说明积蓄能量
    atr14 = out["ATR14"]
    out["F6_atr_shrink"] = -(atr14 / atr14.rolling(20).mean() - 1) * 100  # 正在收缩

    # F7: BB带宽收缩
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_width = (bb_std * 2) / bb_mid * 100
    out["F7_bb_shrink"] = -(bb_width / bb_width.rolling(20).mean() - 1) * 100

    # F8: 均线收敛度 — MAs越靠近, 越可能变盘
    mas = pd.DataFrame({
        "ma5": out["MA5"], "ma10": out["MA10"],
        "ma20": out["MA20"], "ma60": out["MA60"]
    })
    ma_spread = (mas.max(axis=1) - mas.min(axis=1)) / mas.mean(axis=1) * 100
    out["F8_ma_crush"] = -ma_spread  # 负=分散, 正=收敛

    # ==================================================================
    # 因子组3: 量价信号 (Volume-Price Signals)
    # ==================================================================

    # F9: 下跌缩量 — 卖压衰竭
    dn_days = (c < o).rolling(20).sum()
    dn_vol_ratio = (v * (c < o)).rolling(20).sum() / v.rolling(20).sum().replace(0, 1)
    out["F9_selling_exhaust"] = -dn_vol_ratio * 100  # 下跌日量占比越低越好

    # F10: 放量止跌 — 近期有放量阳线
    up_vol = v * (c > o)
    up_vol_ratio = up_vol.rolling(5).sum() / v.rolling(5).sum().replace(0, 1)
    out["F10_buy_volume"] = up_vol_ratio * 100

    # F11: 换手率变化 — 近期活跃度上升
    turnover_proxy = v.rolling(5).mean() / v.rolling(20).mean()
    out["F11_turnover_rise"] = (turnover_proxy - 1) * 100

    # ==================================================================
    # 因子组4: 支撑位 (Support Levels)
    # ==================================================================

    # F12: MA60支撑 — 价格略高于MA60且MA60上行
    ma60 = out["MA60"]
    ma60_slope = (ma60 - ma60.shift(10)) / ma60.shift(10) * 100
    dist_ma60 = (c / ma60 - 1) * 100
    # 价格在MA60上方0~8%, 且MA60上行 → 好买点
    out["F12_ma60_support"] = np.where(
        (dist_ma60 > 0) & (dist_ma60 < 8) & (ma60_slope > -1),
        100 - abs(dist_ma60 - 3) * 10,  # 偏离3%最优
        0
    )

    # F13: 20日低点支撑 — 接近近期低点但有支撑
    low20 = c.rolling(20).min()
    dist_low = (c / low20 - 1) * 100
    out["F13_low_support"] = np.where(dist_low < 5, 100 - dist_low * 20, 0)

    # ==================================================================
    # 因子组5: 价格形态 (Price Patterns)
    # ==================================================================

    # F14: 连续下跌天数 — 超跌反弹
    down_streak = (c < c.shift(1)).astype(int)
    down_streak_count = down_streak.groupby((down_streak == 0).cumsum()).cumsum()
    out["F14_down_streak"] = down_streak_count  # 连跌天数, 3-5天最优

    # F15: 下影线比例 — 多方抵抗
    lower_shadow = np.where(c > o, l - o, l - c) / (h - l).replace(0, 1) * 100
    out["F15_lower_shadow"] = lower_shadow.clip(0, 100)

    # F16: 振幅收缩 — 变盘前兆
    daily_range = (h - l) / c * 100
    out["F16_range_shrink"] = -(daily_range / daily_range.rolling(20).mean() - 1) * 100

    # ==================================================================
    # 因子组6: 风险调整 (Risk-Adjusted)
    # ==================================================================

    # F17: 下行波动率 — 越低越好
    dn_std = c.pct_change().clip(upper=0).rolling(20).std() * np.sqrt(252) * 100
    out["F17_downside_vol"] = -dn_std

    # F18: 收益不对称性 — 近期阳线平均涨幅 > 阴线平均跌幅
    ret_1d = c.pct_change()
    avg_up = ret_1d.clip(lower=0).rolling(20).mean()
    avg_dn = (-ret_1d.clip(upper=0)).rolling(20).mean()
    out["F18_asymmetry"] = (avg_up / avg_dn.replace(0, 1) - 1) * 100

    # F19: 波动率风险溢价 — 低波动异象 (A股也成立)
    vol_20d = c.pct_change().rolling(20).std() * np.sqrt(252) * 100
    out["F19_low_vol"] = -vol_20d

    # F20: 最大回撤程度 — 近期回撤越大, 反弹越强
    peak20 = c.rolling(20).max()
    dd20 = (c / peak20 - 1) * 100
    out["F20_drawdown"] = -dd20  # 正=回撤大(超跌)

    return out


FACTOR_LIST = [
    ("F1_rev_5d", "5日反转"),
    ("F2_rev_10d", "10日反转"),
    ("F3_rev_20d", "20日反转"),
    ("F4_hh_distance", "距高点距离"),
    ("F5_rsi_oversold", "RSI超卖"),
    ("F6_atr_shrink", "ATR收缩"),
    ("F7_bb_shrink", "布林收缩"),
    ("F8_ma_crush", "均线收敛"),
    ("F9_selling_exhaust", "卖压衰竭"),
    ("F10_buy_volume", "放量买入"),
    ("F11_turnover_rise", "换手上升"),
    ("F12_ma60_support", "MA60支撑"),
    ("F13_low_support", "低点支撑"),
    ("F14_down_streak", "连跌天数"),
    ("F15_lower_shadow", "下影线"),
    ("F16_range_shrink", "振幅收缩"),
    ("F17_downside_vol", "下行波动"),
    ("F18_asymmetry", "收益不对称"),
    ("F19_low_vol", "低波动"),
    ("F20_drawdown", "回撤深度"),
]


def run_factor_ic(pool_size: int = 200, lookback_days: int = 500):
    """对20+候选因子做IC分析"""
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=lookback_days)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    symbols = STOCK_POOL[:pool_size]
    print(f"[因子挖掘] 获取 {len(symbols)} 只股票数据...")
    stock_data = get_batch(symbols, start, end, min_data_days=80)
    print(f"[因子挖掘] 有效: {len(stock_data)} 只")

    # 收集所有股票的周度因子值+前向收益 (只取每周最后一个交易日)
    all_records = []
    for sym, df in stock_data.items():
        try:
            df_f = compute_candidate_factors(df)
            if len(df_f) < 80:
                continue
            # 找每周最后一个有数据的交易日
            df_f["_w"] = df_f.index.map(lambda d: d.isocalendar()[0:2])
            # 记录每周最后一天的真实日期
            last_dates = df_f.groupby("_w")["Close"].apply(lambda x: x.index[-1])
            weekly_last = df_f.loc[last_dates].copy()
            # 前向收益: 下周最后一天 vs 本周最后一天
            for wi in range(len(weekly_last) - 1):
                row = weekly_last.iloc[wi]
                fwd_row = weekly_last.iloc[wi + 1]
                fwd_ret = (fwd_row["Close"] / row["Close"] - 1) * 100
                record = {"dt": weekly_last.index[wi], "fwd_ret": fwd_ret, "sym": sym}
                for col, _ in FACTOR_LIST:
                    record[col] = row.get(col, np.nan)
                all_records.append(record)
        except Exception:
            continue

    combined = pd.DataFrame(all_records)
    print(f"[因子挖掘] 样本点: {len(combined)}")

    # IC分析
    print("\n" + "=" * 80)
    print("  候选因子 Rank IC 分析 (Spearman × 前向5日收益)")
    print("=" * 80)
    print(f"  {'#':<3} {'因子名':<16} {'IC均值':>9} {'IC标准差':>9} {'ICIR':>8} {'胜率':>7} {'评价'}")
    print("-" * 80)

    ic_results = []
    for col, cname in FACTOR_LIST:
        valid = combined.dropna(subset=[col, "fwd_ret"])
        if len(valid) < 30:
            continue
        ic_list = []
        for dt, grp in valid.groupby("dt"):
            if len(grp) < 10:
                continue
            ic, _ = stats.spearmanr(grp[col], grp["fwd_ret"])
            if not np.isnan(ic):
                ic_list.append(ic)
        if len(ic_list) < 10:
            continue
        ic_mean = np.mean(ic_list)
        ic_std = np.std(ic_list, ddof=1)
        icir = ic_mean / ic_std if ic_std > 0 else 0
        hit = sum(1 for x in ic_list if x > 0) / len(ic_list) * 100

        rating = "强有效" if icir > 0.4 else ("有效" if icir > 0.2 else ("弱" if icir > 0.05 else "无效"))

        ic_results.append({
            "col": col, "name": cname, "ic_mean": ic_mean, "ic_std": ic_std,
            "icir": icir, "hit_rate": hit, "n": len(ic_list),
        })

        print(f"  {len(ic_results):<3} {cname:<16} {ic_mean:>+9.5f} {ic_std:>9.5f} {icir:>+8.4f} {hit:>6.1f}% {rating}")

    # 排序
    ic_results.sort(key=lambda x: -x["icir"])

    # 选Top因子
    print("\n" + "=" * 80)
    print("  推荐因子组合 (ICIR > 0 且显著)")
    print("=" * 80)
    selected = [r for r in ic_results if r["icir"] > 0.05]
    if len(selected) < 3:
        selected = ic_results[:5]  # 至少选5个

    for i, r in enumerate(selected):
        print(f"  {i + 1}. {r['name']} ({r['col']}): ICIR={r['icir']:.4f}, Hit={r['hit_rate']:.1f}%")

    # 综合评分测试: 等权组合
    print("\n[综合测试] 等权组合IC:")
    selected_cols = [r["col"] for r in selected]
    valid_all = combined.dropna(subset=selected_cols + ["fwd_ret"])
    valid_all["composite"] = valid_all[selected_cols].apply(
        lambda row: np.mean([(row[c] - valid_all[c].mean()) / valid_all[c].std()
                            for c in selected_cols]), axis=1
    )

    ic_comp = []
    for dt, grp in valid_all.groupby("dt"):
        if len(grp) < 10:
            continue
        ic, _ = stats.spearmanr(grp["composite"], grp["fwd_ret"])
        if not np.isnan(ic):
            ic_comp.append(ic)

    if ic_comp:
        print(f"  综合IC均值: {np.mean(ic_comp):.5f}")
        print(f"  综合ICIR: {np.mean(ic_comp) / np.std(ic_comp, ddof=1):.4f}")
        print(f"  综合胜率: {sum(1 for x in ic_comp if x > 0) / len(ic_comp) * 100:.1f}%")

    # 分位数测试
    print("\n[分位数测试] Composite得分分组 vs 前向5日收益:")
    valid_all["分位"] = valid_all.groupby("dt")["composite"].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates="drop")
    )
    for q in [4, 3, 2, 1, 0]:
        grp = valid_all[valid_all["分位"] == q]
        label = "Q5(Top)" if q == 4 else f"Q{q + 1}" if q > 0 else "Q1(Bottom)"
        if len(grp) > 0:
            print(f"  {label}: avg 5d ret = {grp['fwd_ret'].mean():+.4f}%, N={len(grp)}")

    return ic_results, selected, combined


if __name__ == "__main__":
    run_factor_ic(pool_size=200)
