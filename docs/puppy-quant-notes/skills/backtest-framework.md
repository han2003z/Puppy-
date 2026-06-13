# Skill: 策略回测框架 + 30坑检查清单

> 基于Puppy方法论 — 回测框架设计 + 防坑检查清单

---

## Event-Driven回测框架核心类

```python
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional, Callable

@dataclass
class Order:
    symbol: str
    side: str  # 'buy' or 'sell'
    quantity: int
    order_type: str  # 'market' or 'limit'
    limit_price: Optional[float] = None

class BacktestEngine:
    def __init__(
        self,
        initial_capital: float = 1_000_000,
        commission_rate: float = 0.0003,  # 万三
        slippage_pct: float = 0.001,       # 0.1% 滑点
        max_position_pct: float = 0.1,     # 单票最大10%
    ):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions = {}      # symbol → shares
        self.nav_history = []
        self.trade_history = []
        
    def run(self, data: pd.DataFrame, signal_func: Callable):
        """
        data: MultiIndex DataFrame 日期×股票
              columns: [open, high, low, close, volume, vwap]
        signal_func: 接收(data up to current date) → 返回dict{symbol: weight}
        """
        for date in data.index.get_level_values('date').unique():
            today_data = data.loc[date]
            
            # 1. 生成信号
            signals = signal_func(data.loc[:date])
            
            # 2. 生成订单
            orders = self._generate_orders(signals, today_data)
            
            # 3. 撮合
            for order in orders:
                self._execute_order(order, today_data)
            
            # 4. 盯市
            nav = self._mark_to_market(today_data)
            self.nav_history.append({'date': date, 'nav': nav})
    
    def _execute_order(self, order, market_data):
        price = market_data.loc[order.symbol, 'vwap']
        
        # 滑点
        if order.side == 'buy':
            price *= (1 + self.slippage_pct)
        else:
            price *= (1 - self.slippage_pct)
        
        # 涨跌停检查
        if self._is_limit(market_data.loc[order.symbol]):
            return  # 不成交
        
        # 成交量约束: 不超过当日成交量的5%
        max_qty = market_data.loc[order.symbol, 'volume'] * 0.05 / price
        order.quantity = min(order.quantity, max_qty)
        
        # 执行
        cost = order.quantity * price * (1 + self.commission_rate)
        if order.side == 'buy' and self.cash >= cost:
            self.cash -= cost
            self.positions[order.symbol] = self.positions.get(order.symbol, 0) + order.quantity
        elif order.side == 'sell':
            if self.positions.get(order.symbol, 0) >= order.quantity:
                self.cash += order.quantity * price * (1 - self.commission_rate)
                self.positions[order.symbol] -= order.quantity
```

---

## 30坑检查清单 (回测通过前必查)

### 数据层
- [ ] 使用后复权价格 (前复权=未来数据)
- [ ] 包含退市股票 (幸存者偏差)
- [ ] 财报发布日对齐 (point-in-time)
- [ ] 涨跌停日期标记
- [ ] 异常价格检查 (<0, =0, 闪崩尖点)

### 因子层
- [ ] 每个因子通过了未来函数金标准测试
- [ ] 因子相关性矩阵已检查
- [ ] 中性化在时间序列上的顺序正确 (先切割，再fit)
- [ ] 因子标准化在截面内做 (不是全样本)

### 模型层
- [ ] 样本内/外严格按时间划分(不打乱!)
- [ ] 参数个数 << 有效样本数/10
- [ ] 训练集覆盖>2个完整牛熊周期
- [ ] 有独立的验证集(不参与任何训练)

### 交易层
- [ ] 使用对手价(买一卖一)而非收盘价
- [ ] 设置了合理的滑点(>1跳)
- [ ] 包含了手续费
- [ ] 涨跌停不强制撮合
- [ ] 单笔订单≤当日成交量的5%(容量约束)
- [ ] 单票仓位有上限(≤10%)

### 评价层
- [ ] 分段回测(不是只看全段)
- [ ] 参数敏感性热力图
- [ ] 极端行情压力测试
- [ ] 换手率在合理范围

---

## 参数敏感性分析

```python
def parameter_sensitivity(
    strategy_func, 
    param_name: str, 
    param_range: list,
    data: pd.DataFrame
):
    """测试策略对参数的敏感性"""
    results = []
    for param_value in param_range:
        kwargs = {param_name: param_value}
        nav = run_backtest(strategy_func, data, **kwargs)
        
        results.append({
            'param_value': param_value,
            'annual_return': compute_annual_return(nav),
            'sharpe': compute_sharpe(nav),
            'max_drawdown': compute_max_drawdown(nav),
        })
    
    df = pd.DataFrame(results)
    
    # 稳健性判断: 最优参数±20%区间内, 绩效变化<30%
    best_idx = df['sharpe'].idxmax()
    best_param = df.loc[best_idx, 'param_value']
    best_sharpe = df.loc[best_idx, 'sharpe']
    
    nearby = df[
        (df['param_value'] >= best_param * 0.8) & 
        (df['param_value'] <= best_param * 1.2)
    ]
    sharpe_range = (nearby['sharpe'].max() - nearby['sharpe'].min()) / best_sharpe
    
    print(f"最优参数: {best_param}")
    print(f"±20%区间内夏普变化: {sharpe_range:.1%}")
    print(f"{'✅ 稳健' if sharpe_range < 0.3 else '❌ 参数敏感，可能过拟合'}")
    
    return df
```

---

## 实盘过渡清单

```
回测完成且满足所有30坑检查
  ↓ (不要急着实盘!)
模拟盘 3个月
  □ 成交率 > 90%?
  □ 滑点 < 预期?
  □ 延迟 < 策略容忍度?
  □ 断流事件 < 2次/月?
  ↓
小资金实盘 (目标规模的5-10%)
  □ 1个月后绩效与模拟盘一致?
  □ 心理上能承受正常回撤?
  ↓
逐步加仓
  □ 每1-2个月加仓20%，直至目标规模
```
