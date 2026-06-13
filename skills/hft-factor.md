# Skill: 高频因子构造与回测

> 基于Puppy方法论 — OrderBook因子的提取、构造和回测

---

## OrderBook因子提取模板

```python
import pandas as pd
import numpy as np

def extract_orderbook_factors(lob_data: pd.DataFrame) -> pd.DataFrame:
    """
    从订单簿快照数据提取高频因子
    
    lob_data 列:
    - timestamp, symbol
    - bid_price_1..bid_price_5, bid_vol_1..bid_vol_5
    - ask_price_1..ask_price_5, ask_vol_1..ask_vol_5
    """
    factors = pd.DataFrame()
    
    # === 基础变量 ===
    factors['mid_price'] = (lob_data['bid_price_1'] + lob_data['ask_price_1']) / 2
    factors['spread'] = lob_data['ask_price_1'] - lob_data['bid_price_1']
    factors['spread_bps'] = factors['spread'] / factors['mid_price'] * 10000
    
    # === 因子1: 订单簿不平衡 (OBI) ===
    for n in [1, 3, 5]:
        bid_vols = lob_data[[f'bid_vol_{i}' for i in range(1, n+1)]].sum(axis=1)
        ask_vols = lob_data[[f'ask_vol_{i}' for i in range(1, n+1)]].sum(axis=1)
        factors[f'OBI_{n}'] = (bid_vols - ask_vols) / (bid_vols + ask_vols)
    
    # === 因子2: 加权价格偏离 ===
    for n in [1, 3, 5]:
        bid_cols_price = [f'bid_price_{i}' for i in range(1, n+1)]
        bid_cols_vol = [f'bid_vol_{i}' for i in range(1, n+1)]
        ask_cols_price = [f'ask_price_{i}' for i in range(1, n+1)]
        ask_cols_vol = [f'ask_vol_{i}' for i in range(1, n+1)]
        
        bid_vwap = (lob_data[bid_cols_price] * lob_data[bid_cols_vol]).sum(axis=1) / lob_data[bid_cols_vol].sum(axis=1)
        ask_vwap = (lob_data[ask_cols_price] * lob_data[ask_cols_vol]).sum(axis=1) / lob_data[ask_cols_vol].sum(axis=1)
        
        # 价格重心偏离度
        factors[f'price_deviation_{n}'] = (
            (ask_vwap - factors['mid_price']) - 
            (factors['mid_price'] - bid_vwap)
        ) / factors['mid_price']
    
    # === 因子3: 订单簿斜率 ===
    factors['bid_slope'] = (lob_data['bid_vol_1'] - lob_data['bid_vol_5']) / 4
    factors['ask_slope'] = (lob_data['ask_vol_1'] - lob_data['ask_vol_5']) / 4
    factors['slope_imbalance'] = factors['bid_slope'] - factors['ask_slope']
    
    # === 因子4: Spread变化 ===
    factors['spread_change'] = factors['spread'].diff() / factors['spread'].shift(1)
    
    # === 因子5: 成交量加权深度 ===
    factors['depth_imbalance'] = (
        lob_data['bid_vol_1'] * lob_data['bid_price_1'] - 
        lob_data['ask_vol_1'] * lob_data['ask_price_1']
    ) / (
        lob_data['bid_vol_1'] * lob_data['bid_price_1'] + 
        lob_data['ask_vol_1'] * lob_data['ask_price_1']
    )
    
    return factors
```

---

## 高频因子回测的特殊考虑

### 延迟模拟

```python
def simulate_latency(signal_time, execution_time, latency_ms=10):
    """
    高频策略必须模拟延迟
    
    信号在 t 时刻生成 → 执行在 t + latency_ms
    时间段内的市场变化可能让信号完全失效
    """
    # 信号生成时刻的mid_price
    signal_price = get_price(signal_time)
    # 实际执行时刻的mid_price
    exec_price = get_price(execution_time)
    
    slippage_impact = abs(exec_price - signal_price) / signal_price
    return slippage_impact
```

### Tick数据质量检查

```python
def check_tick_quality(tick_data: pd.DataFrame):
    """Tick数据常见问题"""
    issues = []
    
    # 1. 时间戳乱序
    if not tick_data['timestamp'].is_monotonic_increasing:
        issues.append("时间戳乱序")
    
    # 2. 负spread
    negative_spread = (tick_data['ask_price_1'] - tick_data['bid_price_1']) < 0
    if negative_spread.any():
        issues.append(f"负spread: {negative_spread.sum()}条")
    
    # 3. 零成交量
    zero_vol = (tick_data['bid_vol_1'] == 0) | (tick_data['ask_vol_1'] == 0)
    if zero_vol.any():
        issues.append(f"零成交量: {zero_vol.sum()}条")
    
    # 4. 时间间隔异常
    intervals = tick_data['timestamp'].diff().dropna()
    abnormal = intervals > intervals.quantile(0.99) * 5
    if abnormal.any():
        issues.append(f"异常大间隔: {abnormal.sum()}条")
    
    return issues
```

---

## 高频策略容量估算

```python
def estimate_capacity(
    avg_spread_bps: float,
    avg_volume_per_trade: float,
    trades_per_day: int,
    max_participation_pct: float = 0.05,
):
    """
    估算高频策略的容量
    
    核心约束: 不能占成交量太大比例(通常≤5%)
    """
    cost_per_trade_bps = avg_spread_bps  # 最简单的成本 = spread
    daily_volume = avg_volume_per_trade * trades_per_day
    daily_capacity = daily_volume * max_participation_pct
    
    # 扣除交易成本后的日收益
    daily_pnl = daily_capacity * (alpha_bps - cost_per_trade_bps) / 10000
    
    return {
        'daily_capacity': daily_capacity,
        'cost_per_trade_bps': cost_per_trade_bps,
        'breakeven_alpha_bps': cost_per_trade_bps,
    }
```

---

## 高频因子失败的常见原因

1. **延迟吃掉所有Alpha** — 100ms延迟足以让分钟级预测失效
2. **成交率远<100%** — 你看到的tick是已成交的tick，未成交的tick你看不到
3. **交易所在升级** — 撮合规则变了，历史数据的微观结构不再有效
4. **竞争太激烈** — 你看到的因子别人也在用，Alpha衰减极快
5. **数据是过滤后的** — 你拿到的tick数据已经经过了交易所/数据商的"清洗"
