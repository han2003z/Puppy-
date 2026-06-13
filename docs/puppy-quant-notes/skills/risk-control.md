# Skill: 量化风控 — 实盘风险检查与熔断机制

> 基于Puppy方法论 — 结合骑士资本、天然气穿仓、瑞郎事件等风险案例的最佳实践

---

## 风控架构: 双层防御

```
Layer 1: 策略级风控 (每个策略自己管自己)
  ├── 单笔亏损上限
  ├── 单日亏损上限
  └── 单品种持仓上限

Layer 2: 系统级风控 (独立于策略的全局安全网)
  ├── 总杠杆上限
  ├── 日亏损熔断
  ├── 持仓集中度监控
  └── 异常检测 (价格/成交量/延迟)
```

> 核心原则: **Layer 2 不能依赖 Layer 1。就算所有策略同时出错，Layer 2 也必须能拦住**

---

## 风控参数配置模板

```python
RISK_CONFIG = {
    # === 策略级 ===
    'strategy': {
        'max_position_per_symbol_pct': 0.10,    # 单票≤10%
        'max_loss_per_trade_pct': 0.02,         # 单笔亏损≤2%
        'max_daily_loss_pct': 0.05,             # 单策略日亏损≤5%
        'max_leverage': 2.0,                    # 最大杠杆2倍
    },
    
    # === 系统级 ===
    'system': {
        'max_total_leverage': 3.0,               # 总杠杆≤3倍
        'max_daily_loss_pct': 0.08,              # 总日亏损≤8% → 熔断
        'max_drawdown_pct': 0.25,                # 回撤≥25% → 减仓50%
        'max_concentration_pct': 0.30,           # 单一板块≤30%
        'max_correlation_exposure': 0.70,        # 持仓间最大相关性
    },
    
    # === 异常检测 ===
    'anomaly': {
        'price_change_sd_threshold': 5.0,        # 价格波动>5σ → 暂停
        'spread_widening_threshold': 5.0,        # spread扩大>5倍 → 暂停
        'volume_spike_threshold': 10.0,          # 成交量突增>10倍 → 暂停
        'latency_spike_ms': 500,                 # 延迟>500ms → 暂停
        'disconnection_timeout_sec': 10,         # 断流>10秒 → 紧急平仓
    },
}
```

---

## 熔断机制实现

```python
import time
from datetime import datetime, timedelta

class KillSwitch:
    """
    紧急熔断器 — 不依赖任何策略逻辑，独立运行
    
    规则:
    1. 日亏损 > 阈值 → 立即平仓所有头寸
    2. 回撤 > 阈值 → 减仓
    3. 连续亏损天数 > 阈值 → 暂停交易
    4. 异常检测触发 → 暂停交易
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.start_of_day_nav = None
        self.peak_nav = None
        self.daily_pnl = 0
        self.consecutive_loss_days = 0
        self.status = 'NORMAL'  # NORMAL | WARNING | STOPPED
        
    def check(self, current_nav, positions, market_data):
        """
        每个tick/每分钟调用一次
        返回: (是否继续交易, 需要执行的动作)
        """
        actions = []
        
        # 记录日初NAV
        if self.start_of_day_nav is None:
            self.start_of_day_nav = current_nav
        if self.peak_nav is None:
            self.peak_nav = current_nav
        
        # === 检查1: 日亏损熔断 ===
        daily_pnl_pct = (current_nav - self.start_of_day_nav) / self.start_of_day_nav
        if daily_pnl_pct < -self.config['system']['max_daily_loss_pct']:
            self.status = 'STOPPED'
            actions.append('EMERGENCY_CLOSE_ALL')
            self._alert(f"日亏损熔断触发! 日内亏损: {daily_pnl_pct:.2%}")
            return False, actions
        
        # === 检查2: 回撤控制 ===
        self.peak_nav = max(self.peak_nav, current_nav)
        drawdown = (self.peak_nav - current_nav) / self.peak_nav
        if drawdown > self.config['system']['max_drawdown_pct']:
            self.status = 'WARNING'
            actions.append('REDUCE_POSITIONS_50PCT')
            self._alert(f"回撤警告! 当前回撤: {drawdown:.2%}")
        
        # === 检查3: 异常检测 ===
        anomalies = self._detect_anomalies(market_data)
        if anomalies:
            self.status = 'WARNING'
            actions.append('PAUSE_NEW_ORDERS')
            self._alert(f"异常检测触发: {anomalies}")
        
        # === 检查4: 持仓集中度 ===
        concentration = self._check_concentration(positions)
        if concentration > self.config['system']['max_concentration_pct']:
            actions.append(f'REBALANCE: 板块集中度{concentration:.1%}超标')
        
        # === 检查5: 总杠杆 ===
        total_leverage = self._compute_total_leverage(positions, current_nav)
        if total_leverage > self.config['system']['max_total_leverage']:
            actions.append(f'REDUCE_LEVERAGE: 当前{total_leverage:.1f}x')
        
        return self.status != 'STOPPED', actions
    
    def _detect_anomalies(self, market_data):
        """异常检测"""
        issues = []
        
        # 价格异常波动
        returns = market_data['close'].pct_change()
        z_scores = (returns - returns.rolling(20).mean()) / returns.rolling(20).std()
        if (abs(z_scores) > self.config['anomaly']['price_change_sd_threshold']).any():
            issues.append('价格异常波动')
        
        # Spread异常
        spread = market_data['ask_price_1'] - market_data['bid_price_1']
        avg_spread = spread.rolling(100).mean()
        if (spread / avg_spread > self.config['anomaly']['spread_widening_threshold']).any():
            issues.append('Spread异常扩大 → 流动性危机')
        
        return issues
    
    def _alert(self, message):
        """发送报警 — 邮件/短信/钉钉/企业微信"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[{timestamp}] KILL_SWITCH: {message}")
        # TODO: 接入实际报警通道
    
    def end_of_day(self, current_nav):
        """日终处理"""
        daily_pnl = current_nav - self.start_of_day_nav
        if daily_pnl < 0:
            self.consecutive_loss_days += 1
        else:
            self.consecutive_loss_days = 0
        
        # 连续亏损 → 减仓
        if self.consecutive_loss_days >= 5:
            self._alert(f"连续亏损{self.consecutive_loss_days}天，建议暂停或大幅减仓")
        
        # 重置日初NAV
        self.start_of_day_nav = None
        self.status = 'NORMAL'
```

---

## 部署验证清单 (吸取骑士资本教训)

```
每个策略上线前:
□ 僵尸代码已彻底删除 (grep检查: 没有未被调用的旧模块)
□ 部署脚本包含版本验证 (所有服务器版本号一致)
□ Kill Switch 独立于策略进程运行 (不同进程/不同机器)
□ Kill Switch 可以一键手动触发 (物理按钮/快捷命令)
□ 关键报警有确认机制 (X分钟内未确认 → 自动升级)
□ 回滚方案已文档化且演练过
□ 所有风控参数有明确的上限值
□ 部署后24小时有专人值守
```

---

## 极端场景压力测试

```python
def stress_test(portfolio, scenarios):
    """
    对组合进行极端场景压力测试
    
    scenarios = {
        '2008金融危机': {'equity': -0.50, 'bond': 0.05, 'commodity': -0.40},
        '2020新冠': {'equity': -0.34, 'bond': 0.03, 'commodity': -0.25},
        '瑞郎事件': {'fx': -0.30, 'volatility_spike': True},
        '流动性危机': {'spread_widening': 10, 'volume_drop': 0.80},
    }
    """
    results = {}
    for name, shock in scenarios.items():
        shocked_pnl = apply_shock(portfolio, shock)
        results[name] = {
            'pnl': shocked_pnl,
            'pnl_pct': shocked_pnl / portfolio.nav,
            'margin_call': shocked_pnl < -portfolio.nav * 0.5,
        }
    return results
```

---

## Puppy的风控金句

> "风控不做，一切白做。回测多漂亮的风控缺失策略都会在某个时刻归零"

> "真正的尾部风险是你没见过的那种 — 不要以为历史上最坏的情况就是最坏的情况"

> "Kill Switch 不是你信任的止损单，是一个独立进程里的 `while True: if danger: liquidate_all()`"
