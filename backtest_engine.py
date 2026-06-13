"""
回测引擎 — 验证选股策略的历史表现
模拟：每周调仓、含交易成本、个股止损、基准对比
"""
import datetime
import numpy as np
import pandas as pd
from config import (
    MAX_POSITIONS, STOP_LOSS_PCT, TRAILING_STOP_MA,
    COMMISSION_RATE, STAMP_TAX_RATE, SLIPPAGE_PCT,
    MA_SHORT, MA_MID, MA_LONG, MA_TREND, MAX_HOLDING_DAYS,
    ATR_STOP_MULT, MIN_HOLDING_DAYS, SKIP_MONTHS,
    MIN_ENTRY_SCORE, EXIT_SCORE_THRESHOLD,
)
from data_fetcher import get_daily
from stock_screener import compute_factors

# 交易成本因子
BUY_COST_FACTOR = 1 + COMMISSION_RATE + SLIPPAGE_PCT
SELL_COST_FACTOR = 1 - (COMMISSION_RATE + STAMP_TAX_RATE + SLIPPAGE_PCT)


def _market_breadth(stock_dfs: dict, date) -> float:
    """
    市场宽度指标：多少比例的股票价格在MA20上方
    Returns:
        0.0 ~ 1.0, 越高越好
    """
    above = 0
    total = 0
    for df_s in stock_dfs.values():
        if date in df_s.index:
            i = df_s.index.get_loc(date)
            if i >= 20:
                px = df_s.loc[date, "Close"]
                ma20 = df_s["Close"].iloc[i - 19 : i + 1].mean()
                if pd.notna(px) and pd.notna(ma20) and ma20 > 0:
                    total += 1
                    if px > ma20:
                        above += 1
    if total < 5:
        return 0.5
    return above / total


def _get_valid_weeks(dates: list) -> list:
    """获取日期列表中所有有效周的第一个交易日"""
    if not dates:
        return []
    sorted_dates = sorted(dates)
    weeks = []
    seen = set()
    for d in sorted_dates:
        week_id = d.isocalendar()[0:2]  # (ISO_year, ISO_week)
        if week_id not in seen:
            weeks.append(d)
            seen.add(week_id)
    return weeks


def run_backtest(
    pool_symbols: list,
    start_date: str,
    end_date: str,
    top_n: int = MAX_POSITIONS,
) -> dict:
    """
    运行历史回测

    模拟过程：
    1. 每周一选股（按T-1数据评分）
    2. 等权买入Top N
    3. 持有一周后重新评估
    4. 不在新名单的卖出，新入选的买入
    5. 中途触发止损即时卖出

    Returns:
        {
            'equity_curve': DataFrame (index=date, columns=[portfolio, benchmark]),
            'trade_log': DataFrame,
            'metrics': dict,
            'weekly_holdings': list of dict
        }
    """
    start_ts = pd.Timestamp(start_date[:4] + "-" + start_date[4:6] + "-" + start_date[6:])
    end_ts = pd.Timestamp(end_date[:4] + "-" + end_date[4:6] + "-" + end_date[6:])

    # ============ 1. 拉取所有股票全周期数据 + 基准 ============
    import sys
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print("[回测] 下载全量历史数据...")
    stock_dfs = {}
    loaded = 0
    failed = 0
    for i, sym in enumerate(pool_symbols):
        df = get_daily(sym, start_date, end_date, use_cache=True)
        if not df.empty and len(df) >= 60:
            df = compute_factors(df)
            stock_dfs[sym] = df
            loaded += 1
        else:
            failed += 1
        if (i + 1) % 30 == 0:
            print(f"  进度 {i + 1}/{len(pool_symbols)}: OK={loaded} Fail={failed}")

    # 基准用600036(招行)作为代理
    bench_df = get_daily("600036", start_date, end_date, use_cache=True)

    print(f"[回测] 有效股票: {loaded} 只, 失败: {failed} 只")

    if len(stock_dfs) < 5:
        print(f"[回测] 失败: 有效股票仅{len(stock_dfs)}只, 需要>=5只")
        return {
            "error": f"有效股票数据不足 ({len(stock_dfs)}只/需要>=5只)。请扩大股票池或调整日期范围。"
        }

    # ============ 2. 确定调仓日期（每周） ============
    # 取所有股票日期的并集
    all_dates_set = set()
    for df_s in stock_dfs.values():
        for d in df_s.index:
            if start_ts <= d <= end_ts:
                all_dates_set.add(d)
    all_dates = sorted(all_dates_set)

    rebalance_dates = _get_valid_weeks(all_dates)
    if len(rebalance_dates) < 3:
        print(f"[回测] 失败: 调仓周数不足 ({len(rebalance_dates)}周)")
        return {
            "error": f"调仓周数不足 ({len(rebalance_dates)}周/需要>=3周)。请扩大日期范围。"
        }

    # ============ 3. 模拟交易 ============
    cash = 1_000_000.0  # 初始资金100万
    holdings = {}  # {symbol: {'shares': int, 'entry_price': float, 'entry_date': date}}
    equity_curve = []
    trade_log = []

    for i, rb_date in enumerate(rebalance_dates):
        # 获取当天所有股票的快照价格
        prices_today = {}
        for sym, df in stock_dfs.items():
            if rb_date in df.index:
                prices_today[sym] = df.loc[rb_date, "Close"]

        # 更新持仓市值
        total_value = cash
        for sym, h in holdings.items():
            if sym in prices_today:
                h["current_price"] = prices_today[sym]
                total_value += h["shares"] * h["current_price"]
            else:
                h["current_price"] = h["entry_price"]

        # ---- 检查止损 (专业风控版本) ----
        to_sell = []
        for sym, h in holdings.items():
            px = h.get("current_price", h["entry_price"])
            pnl_pct = (px - h["entry_price"]) / h["entry_price"]
            df_s = stock_dfs.get(sym)
            days_held = (rb_date - h["entry_date"]).days

            # 1) 硬止损 -10% (最短持有期后生效)
            if pnl_pct <= STOP_LOSS_PCT and days_held >= MIN_HOLDING_DAYS:
                to_sell.append((sym, "止损(-10%)"))
                continue

            # 2) ATR动态止损 (从持仓期最高点回落)
            if df_s is not None and rb_date in df_s.index and "ATR14" in df_s.columns:
                atr = df_s.loc[rb_date, "ATR14"]
                if pd.notna(atr) and atr > 0:
                    segment = df_s.loc[h["entry_date"]:rb_date]
                    if not segment.empty:
                        highest = segment["Close"].max()
                        atr_stop = highest - ATR_STOP_MULT * atr
                        if px < atr_stop and days_held >= MIN_HOLDING_DAYS:
                            to_sell.append((sym, "ATR止损"))
                            continue

            # 3) MA60跌破止损 (3%缓冲防假跌破)
            if df_s is not None and rb_date in df_s.index:
                ma60_val = df_s.loc[rb_date, "MA60"]
                if pd.notna(ma60_val) and ma60_val > 0 and px < ma60_val * 0.97:
                    to_sell.append((sym, "破MA60"))
                    continue

            # 4) 持有超期
            if days_held >= MAX_HOLDING_DAYS:
                to_sell.append((sym, "到期"))

        # 执行卖出
        for sym, reason in to_sell:
            h = holdings.pop(sym)
            sell_px = prices_today.get(sym, h["entry_price"])
            sell_value = h["shares"] * sell_px * SELL_COST_FACTOR
            cash += sell_value
            pnl_pct = (sell_px - h["entry_price"]) / h["entry_price"]
            trade_log.append(
                {
                    "股票代码": sym,
                    "买入日期": h["entry_date"].strftime("%Y-%m-%d"),
                    "买入价": round(h["entry_price"], 2),
                    "卖出日期": rb_date.strftime("%Y-%m-%d"),
                    "卖出价": round(sell_px, 2),
                    "收益率": round(pnl_pct * 100, 2),
                    "卖出原因": reason,
                }
            )

        # ---- 市场宽度判断 + 日历防御 ----
        month = rb_date.month
        if month in SKIP_MONTHS:
            effective_max_positions = 0
            min_buy_score = 99  # 1月/4月不买
        else:
            breadth = _market_breadth(stock_dfs, rb_date)
            if breadth < 0.25:
                effective_max_positions = 0
                min_buy_score = 80
            elif breadth < 0.40:
                effective_max_positions = max(1, MAX_POSITIONS // 3)
                min_buy_score = 70
            elif breadth < 0.55:
                effective_max_positions = max(2, MAX_POSITIONS // 2)
                min_buy_score = 60
            else:
                effective_max_positions = MAX_POSITIONS
                min_buy_score = MIN_ENTRY_SCORE

        # ---- 选股并买入 ----
        # 用截止到rb_date的数据评分
        scores = []
        for sym, df in stock_dfs.items():
            if sym in holdings:
                continue  # 已持有，不重复买
            hist = df.loc[:rb_date]
            if len(hist) < 60:
                continue
            last = hist.iloc[-1]
            close = last["Close"]
            if pd.isna(close) or close <= 0:
                continue

            # 快速评分
            try:
                from stock_screener import (
                    score_trend_alignment,
                    score_momentum,
                    score_volume_quality,
                    score_relative_strength,
                    score_pullback_setup,
                    score_volatility_fit,
                )
                from config import FACTOR_WEIGHTS

                s_t = score_trend_alignment(hist)
                s_m = score_momentum(hist)
                s_v = score_volume_quality(hist)
                s_r = score_relative_strength(hist)
                s_p = score_pullback_setup(hist)
                s_vo = score_volatility_fit(hist)

                w = FACTOR_WEIGHTS
                tw = sum(w.values())
                composite = (
                    s_t * w["trend_alignment"]
                    + s_m * w["momentum"]
                    + s_v * w["volume_quality"]
                    + s_r * w["relative_strength"]
                    + s_p * w["pullback_setup"]
                    + s_vo * w["volatility_fit"]
                ) / tw

                scores.append(
                    {
                        "sym": sym,
                        "score": composite,
                        "price": close,
                    }
                )
            except Exception:
                continue

        scores.sort(key=lambda x: x["score"], reverse=True)

        # 买入Top N (考虑市场状态)
        slots = effective_max_positions - len(holdings)
        for s in scores[:slots]:
            if s["score"] < min_buy_score:
                break
            buy_px = s["price"] * BUY_COST_FACTOR
            allocation = (total_value / max(1, effective_max_positions)) * 0.95
            shares = int(allocation / buy_px / 100) * 100  # 整手
            if shares < 100:
                continue
            cost = shares * buy_px
            if cost <= cash:
                cash -= cost
                holdings[s["sym"]] = {
                    "shares": shares,
                    "entry_price": s["price"],
                    "entry_date": rb_date,
                    "current_price": s["price"],
                }

        # ---- 记录资金曲线 ----
        portfolio_value = cash
        for sym, h in holdings.items():
            px = h.get("current_price", h["entry_price"])
            portfolio_value += h["shares"] * px

        # 基准曲线
        bench_value = 1_000_000
        if not bench_df.empty and rb_date in bench_df.index:
            bench_ret = (
                bench_df.loc[rb_date, "Close"] / bench_df.iloc[0]["Close"]
            )
            bench_value = 1_000_000 * bench_ret

        equity_curve.append(
            {
                "日期": rb_date,
                "组合净值": round(portfolio_value, 0),
                "现金": round(cash, 0),
                "持仓数": len(holdings),
            }
        )

    # ============ 4. 计算指标 ============
    eq_df = pd.DataFrame(equity_curve)
    if eq_df.empty:
        return {}

    eq_df["收益率"] = eq_df["组合净值"].pct_change()
    total_return = (eq_df["组合净值"].iloc[-1] / 1_000_000 - 1) * 100

    # 最大回撤
    peak = eq_df["组合净值"].cummax()
    drawdown = (eq_df["组合净值"] - peak) / peak * 100
    max_dd = drawdown.min()

    # 胜率（按周）
    weekly_win = (eq_df["收益率"] > 0).sum() / max(eq_df["收益率"].notna().sum(), 1) * 100

    # 夏普比率
    rf_weekly = 0.03 / 52
    excess = eq_df["收益率"] - rf_weekly
    sharpe = (
        excess.mean() / excess.std() * np.sqrt(52) if excess.std() > 0 else 0
    )

    # 卡尔玛比率
    calmar = total_return / abs(max_dd) if max_dd != 0 else 0

    trades_df = pd.DataFrame(trade_log)
    if not trades_df.empty:
        trade_win_rate = (trades_df["收益率"] > 0).sum() / len(trades_df) * 100
        avg_trade_return = trades_df["收益率"].mean()
    else:
        trade_win_rate = 0
        avg_trade_return = 0

    metrics = {
        "累计收益率": f"{total_return:.1f}%",
        "最大回撤": f"{max_dd:.1f}%",
        "周胜率": f"{weekly_win:.1f}%",
        "交易胜率": f"{trade_win_rate:.1f}%",
        "总交易次数": len(trades_df),
        "平均单笔收益": f"{avg_trade_return:.1f}%",
        "夏普比率": round(sharpe, 2),
        "卡尔玛比率": round(calmar, 2),
        "最终持仓数": len(holdings),
    }

    return {
        "equity_curve": eq_df,
        "trade_log": trades_df,
        "metrics": metrics,
    }


def backtest_single_stock(df: pd.DataFrame) -> dict:
    """
    单股历史回测 — 专业风控版本
    入场: 得分>=60 + MA20向上 + 价格在MA60上方 + 非防御月
    出场: ATR动态止损 / 得分恶化 / MA60跌破+缓冲 / 到期
    """
    from stock_screener import (
        score_trend_alignment, score_momentum, score_volume_quality,
        score_relative_strength, score_pullback_setup, score_volatility_fit,
    )

    df = compute_factors(df)
    if len(df) < 60:
        return {"trades": [], "buy_markers": [], "sell_markers": [], "metrics": {}, "score_series": []}

    dates = sorted(df.index.tolist())
    weeks = set(_get_valid_weeks([d for d in dates if d >= dates[60]]))

    trades = []
    buy_markers = []
    sell_markers = []
    score_series = []

    holding = False
    entry_price = 0.0
    entry_date = None
    highest_close = 0.0  # 持仓期间最高收盘价 (ATR止损基准)

    for i, (dt, row) in enumerate(df.iterrows()):
        if dt < dates[60]:
            continue

        hist = df.loc[:dt]
        if len(hist) < 60:
            continue
        close = row["Close"]
        atr = row.get("ATR14", 0)
        ma60 = row.get("MA60", float("nan"))
        if pd.isna(close) or close <= 0:
            continue

        # 计算综合得分
        try:
            s_t = score_trend_alignment(hist)
            s_m = score_momentum(hist)
            s_v = score_volume_quality(hist)
            s_r = score_relative_strength(hist)
            s_p = score_pullback_setup(hist)
            s_vo = score_volatility_fit(hist)
            composite = (
                s_t * 30 + s_m * 25 + s_v * 15 + s_r * 12 + s_p * 8 + s_vo * 10
            ) / 100
        except Exception:
            composite = 0

        score_series.append((dt, composite))

        # ---- 持仓风控 (每日检查) ----
        if holding:
            days_held = (dt - entry_date).days
            pnl_pct = (close - entry_price) / entry_price
            exit_reason = None

            # 更新持仓期间最高价
            if close > highest_close:
                highest_close = close

            # 1) 硬止损 -10% (任何情况触发)
            if pnl_pct <= STOP_LOSS_PCT and days_held >= MIN_HOLDING_DAYS:
                exit_reason = "止损(-10%)"

            # 2) ATR动态止损 (从最高点回落 2.5*ATR)
            elif pd.notna(atr) and atr > 0 and highest_close > 0:
                atr_stop = highest_close - ATR_STOP_MULT * atr
                if close < atr_stop and days_held >= MIN_HOLDING_DAYS:
                    exit_reason = f"ATR止损"

            # 3) 得分恶化 (趋势已坏)
            elif composite < EXIT_SCORE_THRESHOLD:
                exit_reason = "得分恶化"

            # 4) MA60 跌破 + 3%缓冲 (避免假跌破)
            elif pd.notna(ma60) and ma60 > 0 and close < ma60 * 0.97:
                exit_reason = "破MA60"

            # 5) 持有超期
            elif days_held >= MAX_HOLDING_DAYS:
                exit_reason = "到期"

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
                holding = False
                entry_price = 0.0
                entry_date = None
                highest_close = 0.0

        # ---- 选股信号 (每周检查) ----
        if dt in weeks and not holding:
            month = dt.month
            # 日历防御: 跳过1月和4月
            if month in SKIP_MONTHS:
                continue

            if composite >= MIN_ENTRY_SCORE:
                # 入场条件验证
                ma20_ok = row.get("MA20", 0) > 0 and close > row["MA20"] * 0.95
                ma60_ok = pd.notna(ma60) and close > ma60

                if ma20_ok and ma60_ok:
                    entry_price = close
                    entry_date = dt
                    highest_close = close
                    holding = True
                    buy_markers.append((dt, close))

    # 期末强平
    if holding:
        last_close = df.iloc[-1]["Close"]
        pnl_pct = (last_close - entry_price) / entry_price
        trades.append({
            "买入日期": entry_date.strftime("%Y-%m-%d") if entry_date else "",
            "卖出日期": df.index[-1].strftime("%Y-%m-%d"),
            "买入价": round(entry_price, 2),
            "卖出价": round(last_close, 2),
            "收益率": round(pnl_pct * 100, 2),
            "卖出原因": "期末平仓",
            "持有天数": (df.index[-1] - entry_date).days if entry_date else 0,
        })
        sell_markers.append((df.index[-1], last_close, "期末平仓"))

    # 计算指标
    if trades:
        total_return = sum(t["收益率"] for t in trades)
        win_count = sum(1 for t in trades if t["收益率"] > 0)
        win_rate = win_count / len(trades) * 100
        avg_return = total_return / len(trades)
    else:
        total_return = win_rate = avg_return = 0

    metrics = {
        "总交易次数": len(trades),
        "累计收益率": f"{total_return:.1f}%",
        "胜率": f"{win_rate:.1f}%",
        "平均单笔": f"{avg_return:.1f}%",
        "盈利次数": sum(1 for t in trades if t["收益率"] > 0),
        "亏损次数": sum(1 for t in trades if t["收益率"] <= 0),
    }

    return {
        "trades": trades,
        "buy_markers": buy_markers,
        "sell_markers": sell_markers,
        "metrics": metrics,
        "score_series": score_series,
    }


if __name__ == "__main__":
    from config import STOCK_POOL

    today = datetime.date.today()
    start = (today - datetime.timedelta(days=365)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    result = run_backtest(STOCK_POOL[:50], start, end)
    if result:
        if "error" in result:
            print(f"Backtest error: {result['error']}")
        else:
            print("\n=== Backtest Metrics ===")
            for k, v in result["metrics"].items():
                print(f"  {k}: {v}")
            print(f"\nRecent trades:")
            if not result["trade_log"].empty:
                print(result["trade_log"].tail(10).to_string())
