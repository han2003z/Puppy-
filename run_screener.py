"""
CLI 选股扫描器 — 适合定时任务/手动运行
用法: python run_screener.py
输出: reports/选股报告_YYYYMMDD.csv
"""
import sys
import datetime
import os
import time
from config import STOCK_POOL, REPORT_DIR, MAX_POSITIONS
from data_fetcher import get_batch, get_daily
from stock_screener import rank_stocks


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    today = datetime.date.today()
    start = (today - datetime.timedelta(days=500)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"[{timestamp}] LongTou Stock Screener started")
    print(f"Date range: {start} ~ {end}")
    print(f"Stock pool: {len(STOCK_POOL)} stocks")

    # ============ Step 1: Fetch data ============
    print("\n[Step 1/3] Fetching market data...")
    stock_data = get_batch(
        STOCK_POOL,
        start,
        end,
        progress_callback=lambda i, t, s: print(
            f"  [{i+1}/{t}] {s}", end="\r"
        ),
    )
    print(f"\n  Valid stocks: {len(stock_data)} / {len(STOCK_POOL)}")

    if not stock_data:
        print("[ERROR] No valid data. Check network.")
        return

    # ============ Step 2: Score & Rank ============
    print("\n[Step 2/3] Multi-factor scoring...")
    rank_df = rank_stocks(stock_data)

    if rank_df.empty:
        print("[ERROR] No stocks passed screening.")
        return

    # ============ Step 3: Save reports ============
    print("\n[Step 3/3] Saving reports...")
    os.makedirs(REPORT_DIR, exist_ok=True)

    report_path = os.path.join(REPORT_DIR, f"选股报告_{today.strftime('%Y%m%d')}.csv")
    rank_df.to_csv(report_path, index=True, encoding="utf-8-sig")
    print(f"  Full ranking saved: {report_path}")

    top_path = os.path.join(REPORT_DIR, f"精选推荐_{today.strftime('%Y%m%d')}.csv")
    top_n = rank_df.head(MAX_POSITIONS)
    top_n.to_csv(top_path, index=True, encoding="utf-8-sig")
    print(f"  Top picks saved: {top_path}")

    # ============ Print summary ============
    print("\n" + "=" * 60)
    print(f"TOP {MAX_POSITIONS} PICKS (Score >= 50)")
    print("=" * 60)
    top = rank_df.head(MAX_POSITIONS)
    for _, row in top.iterrows():
        score = row["综合得分"]
        sym = row["股票代码"]
        price = row["现价"]
        trend = row["趋势得分"]
        mom = row["动量得分"]
        vol = row["量价得分"]
        pb = row["回踩得分"]

        if score >= 75:
            icon = "[STRONG]"
        elif score >= 60:
            icon = "[GOOD] "
        else:
            icon = "[WATCH]"

        print(
            f"  {icon} {sym} | Score:{score:.0f} | Price:{price:.2f} | "
            f"Trend:{trend:.0f} Mom:{mom:.0f} Vol:{vol:.0f} PB:{pb:.0f}"
        )

    avg = rank_df["综合得分"].mean()
    above_60 = (rank_df["综合得分"] >= 60).sum()
    print(f"\nStats: Avg={avg:.1f} | >=60: {above_60} | Total valid: {len(rank_df)}")

    print(f"\nDone!")
    print("Run 'streamlit run app.py' to view the dashboard.")


if __name__ == "__main__":
    main()
