"""
回测引擎 V2 — 数据驱动策略验证
使用 factor_mining 筛选出的因子 + 专业风控
"""
import datetime
import numpy as np
import pandas as pd
from config import (
    MAX_POSITIONS, STOP_LOSS_PCT, ATR_STOP_MULT,
    COMMISSION_RATE, STAMP_TAX_RATE, SLIPPAGE_PCT,
    MAX_HOLDING_DAYS, MIN_HOLDING_DAYS,
    SKIP_MONTHS, MIN_ENTRY_SCORE, EXIT_SCORE_THRESHOLD,
    MIN_DAILY_VALUE, MIN_ATR_PCT, MAX_ATR_PCT, MIN_PRICE,
)
from data_fetcher import get_daily
from strategy_v2 import compute_all_factors, compute_composite, DEFAULT_FACTOR_POOL, DEFAULT_WEIGHTS

BUY_COST = 1 + COMMISSION_RATE + SLIPPAGE_PCT
SELL_COST = 1 - (COMMISSION_RATE + STAMP_TAX_RATE + SLIPPAGE_PCT)


def _get_valid_weeks(dates: list) -> list:
    if not dates:
        return []
    sorted_dates = sorted(dates)
    weeks, seen = [], set()
    for d in sorted_dates:
        week_id = d.isocalendar()[0:2]
        if week_id not in seen:
            weeks.append(d)
            seen.add(week_id)
    return weeks


def _market_breadth(stock_dfs: dict, date) -> float:
    above, total = 0, 0
    for df_s in stock_dfs.values():
        if date in df_s.index:
            i = df_s.index.get_loc(date)
            if i >= 20:
                px = df_s.loc[date, "Close"]
                ma20 = df_s["Close"].iloc[i - 19:i + 1].mean()
                if pd.notna(px) and pd.notna(ma20) and ma20 > 0:
                    total += 1
                    if px > ma20:
                        above += 1
    return above / total if total >= 5 else 0.5


def run_backtest_v2(
    pool_symbols: list,
    start_date: str,
    end_date: str,
    top_n: int = MAX_POSITIONS,
    factor_weights: dict = None,
) -> dict:
    """
    V2 回测 — 均值回归因子 + 专业风控
    """
    import sys
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    if factor_weights is None:
        factor_weights = DEFAULT_WEIGHTS

    start_ts = pd.Timestamp(f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}")
    end_ts = pd.Timestamp(f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}")

    print("[回测V2] 下载数据...")
    stock_dfs = {}
    loaded, failed = 0, 0
    for i, sym in enumerate(pool_symbols):
        df = get_daily(sym, start_date, end_date, use_cache=True)
        if not df.empty and len(df) >= 60:
            stock_dfs[sym] = df
            loaded += 1
        else:
            failed += 1
        if (i + 1) % 50 == 0:
            print(f"  进度 {i + 1}/{len(pool_symbols)}: OK={loaded} Fail={failed}")

    print(f"[回测V2] 有效: {loaded}, 失败: {failed}")

    if len(stock_dfs) < 5:
        return {"error": f"有效股票仅{len(stock_dfs)}只"}

    # 确定调仓周
    all_dates_set = set()
    for df_s in stock_dfs.values():
        for d in df_s.index:
            if start_ts <= d <= end_ts:
                all_dates_set.add(d)
    all_dates = sorted(all_dates_set)
    rebalance_dates = _get_valid_weeks(all_dates)

    if len(rebalance_dates) < 3:
        return {"error": f"调仓周数不足 ({len(rebalance_dates)}周)"}

    # 模拟交易
    cash = 1_000_000.0
    holdings = {}
    equity_curve = []
    trade_log = []

    for rb_date in rebalance_dates:
        prices_today = {}
        for sym, df in stock_dfs.items():
            if rb_date in df.index:
                prices_today[sym] = df.loc[rb_date, "Close"]

        total_value = cash
        for sym, h in holdings.items():
            h["current_price"] = prices_today.get(sym, h["entry_price"])
            total_value += h["shares"] * h["current_price"]

        # 检查止损
        to_sell = []
        for sym, h in holdings.items():
            px = h.get("current_price", h["entry_price"])
            pnl_pct = (px - h["entry_price"]) / h["entry_price"]
            days_held = (rb_date - h["entry_date"]).days

            # 均值回归专用: 快进快出
            # 1) 止盈 +5%
            if pnl_pct >= 0.05:
                to_sell.append((sym, "止盈(+5%)"))
            # 2) 止损 -7%
            elif pnl_pct <= -0.07 and days_held >= MIN_HOLDING_DAYS:
                to_sell.append((sym, "止损(-7%)"))
            # 3) 持有超2周强制清仓
            elif days_held >= 14:
                to_sell.append((sym, "到期(14天)"))

        for sym, reason in to_sell:
            h = holdings.pop(sym)
            sell_px = prices_today.get(sym, h["entry_price"])
            sell_value = h["shares"] * sell_px * SELL_COST
            cash += sell_value
            pnl_pct = (sell_px - h["entry_price"]) / h["entry_price"]
            trade_log.append({
                "股票代码": sym, "买入日期": h["entry_date"].strftime("%Y-%m-%d"),
                "买入价": round(h["entry_price"], 2),
                "卖出日期": rb_date.strftime("%Y-%m-%d"),
                "卖出价": round(sell_px, 2),
                "收益率": round(pnl_pct * 100, 2), "卖出原因": reason,
            })

        # 市场宽度 + 日历防御
        month = rb_date.month
        if month in SKIP_MONTHS:
            effective_max = 0
            min_score = 99
        else:
            breadth = _market_breadth(stock_dfs, rb_date)
            if breadth < 0.25:
                effective_max, min_score = 0, 80
            elif breadth < 0.40:
                effective_max, min_score = max(1, MAX_POSITIONS // 3), 70
            elif breadth < 0.55:
                effective_max, min_score = max(2, MAX_POSITIONS // 2), 60
            else:
                effective_max, min_score = MAX_POSITIONS, MIN_ENTRY_SCORE

        # 选股
        scores = []
        for sym, df in stock_dfs.items():
            if sym in holdings:
                continue
            hist = df.loc[:rb_date]
            if len(hist) < 60:
                continue
            try:
                df_f = compute_all_factors(hist)
                last = df_f.iloc[-1]
                close = last["Close"]
                if pd.isna(close) or close < MIN_PRICE:
                    continue
                # 前置过滤
                atr14 = last.get("ATR14", 0)
                if atr14 > 0 and (atr14 / close * 100 < MIN_ATR_PCT or atr14 / close * 100 > MAX_ATR_PCT):
                    continue
                dv = (df_f["Volume"] * df_f["Close"]).rolling(20).mean().iloc[-1]
                if pd.notna(dv) and dv < MIN_DAILY_VALUE:
                    continue
                composite = compute_composite(df_f, factor_weights).iloc[-1]
                scores.append({"sym": sym, "score": composite, "price": close})
            except Exception:
                continue

        # Z-score → 百分位排名 (每周截面排名, 0-100)
        if scores:
            raw = [s["score"] for s in scores]
            # 用rank转百分位
            ranked = pd.Series(raw).rank(pct=True) * 100
            for i, s in enumerate(scores):
                s["pct_score"] = ranked.iloc[i]

        scores.sort(key=lambda x: x["score"], reverse=True)
        slots = effective_max - len(holdings)
        for s in scores[:slots]:
            if s.get("pct_score", 0) < min_score:
                break
            buy_px = s["price"] * BUY_COST
            allocation = (total_value / max(1, effective_max)) * 0.95
            shares = int(allocation / buy_px / 100) * 100
            if shares < 100:
                continue
            cost = shares * buy_px
            if cost <= cash:
                cash -= cost
                holdings[s["sym"]] = {
                    "shares": shares, "entry_price": s["price"],
                    "entry_date": rb_date, "current_price": s["price"],
                }

        # 记录资金曲线
        portfolio_value = cash
        for sym, h in holdings.items():
            portfolio_value += h["shares"] * h.get("current_price", h["entry_price"])
        equity_curve.append({
            "日期": rb_date, "组合净值": round(portfolio_value, 0),
            "现金": round(cash, 0), "持仓数": len(holdings),
        })

    # 计算指标
    eq_df = pd.DataFrame(equity_curve)
    if eq_df.empty:
        return {}

    eq_df["收益率"] = eq_df["组合净值"].pct_change()
    total_return = (eq_df["组合净值"].iloc[-1] / 1_000_000 - 1) * 100
    peak = eq_df["组合净值"].cummax()
    drawdown = (eq_df["组合净值"] - peak) / peak * 100
    max_dd = drawdown.min()
    weekly_win = (eq_df["收益率"] > 0).sum() / max(eq_df["收益率"].notna().sum(), 1) * 100

    rf_weekly = 0.03 / 52
    excess = eq_df["收益率"] - rf_weekly
    sharpe = (excess.mean() / excess.std() * np.sqrt(52)) if excess.std() > 0 else 0
    calmar = total_return / abs(max_dd) if max_dd != 0 else 0

    # 月收益
    eq_df["月"] = eq_df["日期"].dt.to_period("M")
    monthly = eq_df.groupby("月")["组合净值"].last().pct_change() * 100
    avg_monthly = monthly.mean()

    trades_df = pd.DataFrame(trade_log)
    if not trades_df.empty:
        trade_win_rate = (trades_df["收益率"] > 0).sum() / len(trades_df) * 100
        avg_trade_return = trades_df["收益率"].mean()
    else:
        trade_win_rate = avg_trade_return = 0

    metrics = {
        "累计收益率": f"{total_return:.1f}%",
        "最大回撤": f"{max_dd:.1f}%",
        "月均收益": f"{avg_monthly:.1f}%",
        "周胜率": f"{weekly_win:.1f}%",
        "交易胜率": f"{trade_win_rate:.1f}%",
        "总交易次数": len(trades_df),
        "平均单笔收益": f"{avg_trade_return:.1f}%",
        "夏普比率": round(sharpe, 2),
        "卡尔玛比率": round(calmar, 2),
    }

    return {
        "equity_curve": eq_df,
        "trade_log": trades_df,
        "metrics": metrics,
    }


def backtest_single_v2(df: pd.DataFrame, factor_weights: dict = None) -> dict:
    """单股回测 V2"""
    if factor_weights is None:
        factor_weights = DEFAULT_WEIGHTS

    df_f = compute_all_factors(df)
    if len(df_f) < 60:
        return {"trades": [], "buy_markers": [], "sell_markers": [], "metrics": {}, "score_series": []}

    dates = sorted(df_f.index.tolist())
    weeks = set(_get_valid_weeks([d for d in dates if d >= dates[60]]))

    trades, buy_markers, sell_markers, score_series = [], [], [], []
    holding, entry_price, entry_date, highest_close = False, 0.0, None, 0.0

    for dt, row in df_f.iterrows():
        if dt < dates[60]:
            continue
        hist = df_f.loc[:dt]
        if len(hist) < 60:
            continue
        close = row["Close"]
        if pd.isna(close) or close <= 0:
            continue

        composite = compute_composite(hist, factor_weights).iloc[-1]
        score_series.append((dt, composite))

        if holding:
            days_held = (dt - entry_date).days
            pnl_pct = (close - entry_price) / entry_price
            exit_reason = None

            # 均值回归: 快进快出
            if pnl_pct >= 0.05:
                exit_reason = "止盈(+5%)"
            elif pnl_pct <= -0.07 and days_held >= MIN_HOLDING_DAYS:
                exit_reason = "止损(-7%)"
            elif days_held >= 14:
                exit_reason = "到期(14天)"
            elif composite < -1.0:
                exit_reason = "得分恶化"

            if exit_reason:
                trades.append({
                    "买入日期": entry_date.strftime("%Y-%m-%d"),
                    "卖出日期": dt.strftime("%Y-%m-%d"),
                    "买入价": round(entry_price, 2),
                    "卖出价": round(close, 2),
                    "收益率": round(pnl_pct * 100, 2),
                    "卖出原因": exit_reason,
                    "持有天数": days_held,
                })
                sell_markers.append((dt, close, exit_reason))
                holding, highest_close = False, 0.0
                entry_price, entry_date = 0.0, None

        if dt in weeks and not holding and dt.month not in SKIP_MONTHS:
            # Z-score threshold: 0.5 = top 30%, 1.0 = top 16%
            if composite >= 0.5:
                ma60 = row.get("MA60", float("nan"))
                if pd.notna(ma60) and close > ma60:
                    entry_price, entry_date = close, dt
                    highest_close = close
                    holding = True
                    buy_markers.append((dt, close))

    if holding:
        last_close = df_f.iloc[-1]["Close"]
        pnl_pct = (last_close - entry_price) / entry_price
        trades.append({
            "买入日期": entry_date.strftime("%Y-%m-%d") if entry_date else "",
            "卖出日期": df_f.index[-1].strftime("%Y-%m-%d"),
            "买入价": round(entry_price, 2), "卖出价": round(last_close, 2),
            "收益率": round(pnl_pct * 100, 2), "卖出原因": "期末平仓",
            "持有天数": (df_f.index[-1] - entry_date).days if entry_date else 0,
        })
        sell_markers.append((df_f.index[-1], last_close, "期末平仓"))

    if trades:
        total_ret = sum(t["收益率"] for t in trades)
        win_count = sum(1 for t in trades if t["收益率"] > 0)
        win_rate = win_count / len(trades) * 100
        avg_ret = total_ret / len(trades)
    else:
        total_ret = win_rate = avg_ret = 0

    return {
        "trades": trades, "buy_markers": buy_markers, "sell_markers": sell_markers,
        "metrics": {
            "总交易次数": len(trades), "累计收益率": f"{total_ret:.1f}%",
            "胜率": f"{win_rate:.1f}%", "平均单笔": f"{avg_ret:.1f}%",
            "盈利次数": sum(1 for t in trades if t["收益率"] > 0),
            "亏损次数": sum(1 for t in trades if t["收益率"] <= 0),
        },
        "score_series": score_series,
    }
