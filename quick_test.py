"""Quick backtest validation"""
import datetime
from config import STOCK_POOL
from backtest_v2 import run_backtest_v2
from strategy_v2 import DEFAULT_WEIGHTS

today = datetime.date.today()
start_1y = (today - datetime.timedelta(days=365)).strftime('%Y%m%d')
start_3y = (today - datetime.timedelta(days=1095)).strftime('%Y%m%d')
end = today.strftime('%Y%m%d')

print('=== 1 Year Backtest ===')
r = run_backtest_v2(STOCK_POOL[:100], start_1y, end, 8, DEFAULT_WEIGHTS)
if 'error' in r:
    print(f"Error: {r['error']}")
else:
    for k, v in r['metrics'].items():
        print(f"  {k}: {v}")
    print(f"  Total trades: {len(r['trade_log'])}")

print()
print('=== 3 Year Backtest ===')
r3 = run_backtest_v2(STOCK_POOL[:100], start_3y, end, 8, DEFAULT_WEIGHTS)
if 'error' in r3:
    print(f"Error: {r3['error']}")
else:
    for k, v in r3['metrics'].items():
        print(f"  {k}: {v}")
