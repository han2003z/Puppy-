"""快速测试 — 用10只股票验证整个流程"""
import datetime
from data_fetcher import get_daily, get_batch
from stock_screener import rank_stocks
from config import STOCK_POOL

today = datetime.date.today()
start = (today - datetime.timedelta(days=500)).strftime("%Y%m%d")
end = today.strftime("%Y%m%d")

pool = STOCK_POOL[:10]
print(f"Testing with: {pool}")
stock_data = get_batch(pool, start, end, min_data_days=50)
print(f"Got data for: {len(stock_data)} stocks")

if stock_data:
    rank_df = rank_stocks(stock_data)
    if not rank_df.empty:
        print(f"Ranking results: {len(rank_df)} stocks ranked")
        cols = ["股票代码", "综合得分", "趋势得分", "动量得分", "现价"]
        print(rank_df[cols].head(5).to_string())
        top_sym = rank_df.iloc[0]["股票代码"]
        top_score = rank_df.iloc[0]["综合得分"]
        print(f"\nTop pick: {top_sym} Score: {top_score}")
    else:
        print("No stocks passed screening")
else:
    print("No data fetched")
