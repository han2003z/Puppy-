"""
回测 V3 — 月度因子轮动策略
核心理念: 每月选Top N股票等权持有, 不做止损(让因子Alpha自然实现)
低换手 + 大分散 = 降低交易成本侵蚀
"""
import datetime, sys
import numpy as np
import pandas as pd
from config import STOCK_POOL, COMMISSION_RATE, STAMP_TAX_RATE, SLIPPAGE_PCT
from data_fetcher import get_daily
from strategy_v2 import compute_all_factors, compute_composite, DEFAULT_WEIGHTS

BUY_COST = 1 + COMMISSION_RATE + SLIPPAGE_PCT
SELL_COST = 1 - (COMMISSION_RATE + STAMP_TAX_RATE + SLIPPAGE_PCT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def _get_monthly_dates(dates: list) -> list:
    """获取每月第一个交易日"""
    if not dates:
        return []
    sorted_dates = sorted(dates)
    months, seen = [], set()
    for d in sorted_dates:
        m = (d.year, d.month)
        if m not in seen:
            months.append(d)
            seen.add(m)
    return months


def run_backtest_v3(pool_symbols: list, start_date: str, end_date: str,
                    top_n: int = 15, factor_weights: dict = None) -> dict:
    """
    月度因子轮动: 每月初选出Top N, 等权持有, 下月初换仓
    """
    if factor_weights is None:
        factor_weights = DEFAULT_WEIGHTS

    start_ts = pd.Timestamp(f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}")
    end_ts = pd.Timestamp(f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}")

    print(f"[V3] Loading {len(pool_symbols)} stocks...")
    stock_dfs = {}
    loaded, failed = 0, 0
    for i, sym in enumerate(pool_symbols):
        df = get_daily(sym, start_date, end_date, use_cache=True)
        if not df.empty and len(df) >= 60:
            stock_dfs[sym] = df
            loaded += 1
        else:
            failed += 1
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pool_symbols)}: OK={loaded} Fail={failed}")
    print(f"[V3] Valid: {loaded}")

    if loaded < 10:
        return {"error": f"Only {loaded} valid stocks"}

    # 月度调仓日期
    all_dates = set()
    for df_s in stock_dfs.values():
        for d in df_s.index:
            if start_ts <= d <= end_ts:
                all_dates.add(d)
    rebalance_dates = _get_monthly_dates(sorted(all_dates))
    if len(rebalance_dates) < 2:
        return {"error": f"Only {len(rebalance_dates)} monthly dates"}

    cash = 1_000_000.0
    holdings = {}
    equity = []
    trade_log = []

    for mi, rb_date in enumerate(rebalance_dates[:-1]):
        next_date = rebalance_dates[mi + 1]

        # 清算上期持仓
        prices_now = {}
        for sym, df in stock_dfs.items():
            if rb_date in df.index:
                prices_now[sym] = df.loc[rb_date, "Close"]

        # 卖出所有持仓
        for sym in list(holdings.keys()):
            h = holdings.pop(sym)
            sell_px = prices_now.get(sym, h["entry_price"])
            cash += h["shares"] * sell_px * SELL_COST
            pnl = (sell_px - h["entry_price"]) / h["entry_price"] * 100
            trade_log.append({
                "股票代码": sym,
                "买入日期": h["entry_date"].strftime("%Y-%m-%d"),
                "买入价": round(h["entry_price"], 2),
                "卖出日期": rb_date.strftime("%Y-%m-%d"),
                "卖出价": round(sell_px, 2),
                "收益率": round(pnl, 2),
                "卖出原因": "月度换仓",
            })

        # 日历防御: 1月/4月空仓
        if rb_date.month in [1, 4]:
            # 将资金转入基准(现金)
            portfolio = cash
            for sym, h in holdings.items():
                px = prices_now.get(sym, h["entry_price"])
                portfolio += h["shares"] * px
            equity.append({"日期": rb_date, "组合净值": round(portfolio, 0), "持仓数": 0})
            # 卖出所有持仓
            for sym in list(holdings.keys()):
                h = holdings.pop(sym)
                cash += h["shares"] * prices_now.get(sym, h["entry_price"]) * SELL_COST
            continue

        # 选股: 基于截止当天数据评分
        scores = []
        for sym, df in stock_dfs.items():
            if len(df.loc[:rb_date]) < 60:
                continue
            try:
                df_f = compute_all_factors(df.loc[:rb_date])
                last = df_f.iloc[-1]
                close = last["Close"]
                if pd.isna(close) or close < 3:
                    continue
                # 基本过滤
                atr14 = last.get("ATR14", 0)
                if atr14 > 0 and (atr14 / close * 100 < 1.5 or atr14 / close * 100 > 7):
                    continue
                daily_val = (df_f["Volume"] * df_f["Close"]).rolling(20).mean().iloc[-1]
                if pd.notna(daily_val) and daily_val < 30_000_000:
                    continue
                composite = compute_composite(df_f, factor_weights).iloc[-1]
                scores.append({"sym": sym, "score": composite, "price": close})
            except Exception:
                continue

        scores.sort(key=lambda x: x["score"], reverse=True)

        # 等权买入Top N
        if scores:
            n_buy = min(top_n, len(scores))
            allocation = cash / n_buy * 0.98  # 留2%现金
            for s in scores[:n_buy]:
                shares = int(allocation / (s["price"] * BUY_COST) / 100) * 100
                if shares < 100:
                    continue
                cost = shares * s["price"] * BUY_COST
                if cost <= cash:
                    cash -= cost
                    holdings[s["sym"]] = {
                        "shares": shares, "entry_price": s["price"],
                        "entry_date": rb_date,
                    }

        # 记录
        portfolio = cash
        for sym, h in holdings.items():
            px = prices_now.get(sym, h["entry_price"])
            portfolio += h["shares"] * px
        equity.append({"日期": rb_date, "组合净值": round(portfolio, 0), "持仓数": len(holdings)})

    # 期末清仓
    final_date = rebalance_dates[-1]
    prices_final = {}
    for sym, df in stock_dfs.items():
        if final_date in df.index:
            prices_final[sym] = df.loc[final_date, "Close"]
    for sym in list(holdings.keys()):
        h = holdings.pop(sym)
        sell_px = prices_final.get(sym, h["entry_price"])
        cash += h["shares"] * sell_px * SELL_COST
    equity.append({"日期": final_date, "组合净值": cash, "持仓数": 0})

    # 指标计算
    eq_df = pd.DataFrame(equity)
    eq_df["月"] = eq_df["日期"].dt.to_period("M")
    monthly = eq_df.groupby("月")["组合净值"].last().pct_change() * 100
    avg_monthly = monthly.mean()

    total_return = (eq_df["组合净值"].iloc[-1] / 1_000_000 - 1) * 100
    peak = eq_df["组合净值"].cummax()
    dd = (eq_df["组合净值"] - peak) / peak * 100
    max_dd = dd.min()

    eq_df["周收益"] = eq_df["组合净值"].pct_change()
    weekly_win = (eq_df["周收益"] > 0).sum() / max(eq_df["周收益"].notna().sum(), 1) * 100
    excess = eq_df["周收益"] - 0.03 / 52
    sharpe = (excess.mean() / excess.std() * np.sqrt(52)) if excess.std() > 0 else 0

    tdf = pd.DataFrame(trade_log)
    if not tdf.empty:
        wr = (tdf["收益率"] > 0).sum() / len(tdf) * 100
        avg_tr = tdf["收益率"].mean()
    else:
        wr = avg_tr = 0

    # 月度统计
    pos_months = sum(1 for m in monthly.index if m.month not in [1, 4])
    monthly_win = sum(1 for v in monthly if v > 0)

    return {
        "equity_curve": eq_df,
        "trade_log": tdf,
        "monthly_returns": monthly,
        "metrics": {
            "累计收益率": f"{total_return:.1f}%",
            "月均收益": f"{avg_monthly:.1f}%",
            "最大回撤": f"{max_dd:.1f}%",
            "周胜率": f"{weekly_win:.1f}%",
            "交易胜率": f"{wr:.1f}%",
            "月胜率": f"{monthly_win}/{len(monthly)}" if len(monthly) > 0 else "N/A",
            "总交易次数": len(tdf),
            "平均单笔": f"{avg_tr:.1f}%",
            "夏普比率": round(sharpe, 2),
        },
    }


if __name__ == "__main__":
    today = datetime.date.today()
    start_1y = (today - datetime.timedelta(days=365)).strftime("%Y%m%d")
    start_3y = (today - datetime.timedelta(days=1095)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    for period, start in [("1Y", start_1y), ("3Y", start_3y)]:
        print(f"\n=== {period} Backtest (500 stocks, Monthly) ===")
        r = run_backtest_v3(STOCK_POOL, start, end, 15)
        if "error" in r:
            print(f"  Error: {r['error']}")
        else:
            for k, v in r["metrics"].items():
                print(f"  {k}: {v}")
            if "monthly_returns" in r:
                print(f"  Monthly returns: {r['monthly_returns'].describe()}")
