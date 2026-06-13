"""快速回测测试 — 30只股票 半年"""
import datetime
from backtest_engine import run_backtest
from config import STOCK_POOL

today = datetime.date.today()
start = (today - datetime.timedelta(days=180)).strftime("%Y%m%d")
end = today.strftime("%Y%m%d")

print(f"Backtest: {start} ~ {end}")
print(f"Pool: {len(STOCK_POOL[:30])} stocks")

result = run_backtest(STOCK_POOL[:30], start, end)
if result:
    print("\n=== BACKTEST METRICS ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")
    print(f"\nTrades: {len(result['trade_log'])}")
else:
    print("Backtest returned empty")
