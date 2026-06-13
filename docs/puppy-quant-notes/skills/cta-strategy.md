# Skill: CTA策略设计 — 从信号到仓位管理

> 基于Puppy方法论 — 完整的CTA策略设计、信号生成、仓位管理和风险控制

---

## CTA策略设计五步框架

```
信号生成 → 品种筛选 → 仓位分配 → 风险控制 → 绩效监控
```

---

## Step 1: 信号生成

### 趋势判断信号模板

```python
import pandas as pd
import numpy as np

def generate_trend_signals(prices: pd.DataFrame, 
                           trend_period: int = 50,
                           volatility_period: int = 20):
    """
    生成趋势跟踪信号
    
    输入: prices (品种 × 日期), 至少包含 ['close', 'high', 'low']
    输出: signals (品种 × 日期) ∈ {-1, 0, 1}
    """
    
    # 趋势方向
    sma = prices['close'].rolling(trend_period).mean()
    trend_up = prices['close'] > sma
    
    # Donchian通道
    highest = prices['high'].rolling(trend_period).max()
    lowest = prices['low'].rolling(trend_period).min()
    
    # 入场: 突破N日高点
    entry_long = prices['close'] >= highest.shift(1)
    # 出场: 跌破N日低点
    exit_long = prices['close'] <= lowest.shift(1)
    
    # 构建信号
    signals = pd.DataFrame(0, index=prices.index, columns=prices['close'].columns)
    
    for symbol in signals.columns:
        in_position = False
        for i in range(trend_period, len(signals)):
            if not in_position and entry_long.iloc[i][symbol]:
                signals.iloc[i, signals.columns.get_loc(symbol)] = 1
                in_position = True
            elif in_position and exit_long.iloc[i][symbol]:
                signals.iloc[i, signals.columns.get_loc(symbol)] = -1
                in_position = False
    
    return signals
```

---

## Step 2: 品种筛选

```python
def screen_instruments(prices, volumes, 
                       min_daily_volume=1e7,     # 日均成交额 > 1000万
                       min_atr_pct=0.02,         # ATR/价格 > 2%
                       min_hurst=0.55):           # Hurst > 0.55 (有趋势性)
    """
    期货品种筛选
    """
    passed = []
    
    for symbol in prices.columns:
        # 1. 流动性检查
        daily_vol = volumes[symbol].mean()
        if daily_vol < min_daily_volume:
            continue
        
        # 2. 波动率检查
        atr = compute_atr(prices[['high', 'low', 'close']][symbol])
        atr_pct = atr / prices['close'][symbol]
        if atr_pct.mean() < min_atr_pct:
            continue
        
        # 3. 趋势性检查
        hurst = compute_hurst(prices['close'][symbol].dropna())
        if hurst < min_hurst:
            continue
        
        passed.append(symbol)
    
    return passed
```

---

## Step 3: 仓位计算 (核心!)

### 基于ATR的仓位分配

```python
def calculate_position_size(
    account_equity: float,
    risk_per_trade_pct: float,  # 例如 0.01 = 1%
    entry_price: float,
    atr: float,
    multiplier: int,            # 合约乘数
    stop_loss_atr_multiple: float = 2,  # 止损 = N × ATR
):
    """
    海龟交易法的核心: 波动率归一化仓位

    原则: 每笔交易对账户的风险暴露相同 (= account × risk%)
    """
    # 每笔交易愿意亏的钱
    risk_amount = account_equity * risk_per_trade_pct
    
    # 止损距离 (在价格空间)
    stop_distance = atr * stop_loss_atr_multiple
    
    # 每手亏损 = 止损距离 × 合约乘数
    loss_per_contract = stop_distance * multiplier
    
    # 仓位 = 愿意亏的钱 / 每手亏损
    position_size = risk_amount / loss_per_contract
    
    return int(position_size)
```

### 等风险预算分配

```python
def equal_risk_allocation(account, instruments, signals, atrs):
    """
    给每个有信号的品种分配相等的风险预算
    """
    active_count = sum(1 for s in signals if s != 0)
    if active_count == 0:
        return {}
    
    risk_per_instrument = account * 0.01 / active_count  # 每个品种1%风险
    
    positions = {}
    for symbol, signal in signals.items():
        if signal != 0:
            positions[symbol] = calculate_position_size(
                account, 0.01, None, atrs[symbol], multiplier=10
            ) * signal  # signal决定了多空方向
    
    return positions
```

---

## Step 4: 组合风险控制

```python
class CTARiskController:
    def __init__(self):
        self.daily_pnl = []
        self.emergency_stop = False
        
    def check_limits(self, positions, current_prices, account_equity):
        """
        多层风控检查
        """
        alerts = []
        
        # 层1: 单品种止损
        for sym, pos in positions.items():
            if pos.unrealized_pnl / account_equity < -0.02:  # 单品种亏损>2%
                alerts.append(f"CLOSE {sym}: 单品种止损")
        
        # 层2: 日内总止损
        daily_pnl_pct = sum(p.unrealized_pnl for p in positions.values()) / account_equity
        if daily_pnl_pct < -0.05:  # 日亏损>5%
            alerts.append("EMERGENCY: 日内止损，平掉所有仓位")
            self.emergency_stop = True
        
        # 层3: 回撤止损
        peak = max(self.daily_pnl) if self.daily_pnl else account_equity
        current = account_equity
        drawdown = (peak - current) / peak
        if drawdown > 0.20:  # 回撤>20%
            alerts.append("WARNING: 回撤超20%，减仓50%")
        
        # 层4: 事件风险
        if is_major_event_day():  # FOMC/非农/OPEC
            alerts.append("INFO: 重大事件日，建议减仓")
        
        return alerts
```

---

## Step 5: 绩效监控

```python
def cta_performance_dashboard(nav_series, trade_history):
    """CTA策略的绩效仪表盘"""
    
    metrics = {
        # 收益
        '年化收益': compute_annual_return(nav_series),
        '月度胜率': compute_monthly_win_rate(nav_series),
        
        # 风险
        '年化波动': compute_annual_volatility(nav_series),
        '最大回撤': compute_max_drawdown(nav_series),
        'Calmar比率': annual_return / max_drawdown,
        
        # 交易
        '胜率': compute_win_rate(trade_history),
        '盈亏比': compute_profit_loss_ratio(trade_history),
        '平均持仓天数': compute_avg_holding_period(trade_history),
        
        # 相关性
        '与股票相关性': compute_correlation(nav_series, stock_index),
    }
    
    return metrics
```

---

## CTA策略设计原则总结

1. **信号简单** — 一个可解释的趋势判断 + 一个可解释的出场逻辑
2. **仓位管理是真正的Alpha** — 波动率越大→仓位越小
3. **分散化是免费的午餐** — 多品种+多周期+多时间框架
4. **接受低胜率** — 35-40%胜率在趋势跟踪中是正常的
5. **回撤期不要改策略** — 回撤是策略的一部分，不是策略失败的证据
