# Skill: 单因子检验流程

> 基于Puppy方法论 — 完整的因子有效性检验SOP

---

## 输入

- 因子值 DataFrame (日期 × 股票 × 因子值)
- 收益率 DataFrame (日期 × 股票 × 下期收益率)
- 行业分类 DataFrame (日期 × 股票 × 行业)

## 检验步骤

### Step 1: Rank IC 检验

```python
import pandas as pd
import numpy as np
from scipy import stats

def compute_rank_ic(factor, forward_return):
    """计算Rank IC序列"""
    ic = factor.rank(axis=1).corrwith(
        forward_return.rank(axis=1), axis=1
    )
    return ic

# 统计量
ic_mean = ic_series.mean()
ic_std = ic_series.std()
ic_ir = ic_mean / ic_std  # Information Ratio
ic_t = ic_mean / (ic_std / np.sqrt(len(ic_series)))
ic_win_rate = (ic_series > 0).mean()
```

**通过标准**:
- |Rank IC均值| > 0.03
- IR > 0.3
- IC t值 > 2.0
- IC胜率 > 55%

### Step 2: 分组回测

```python
def group_backtest(factor, return_forward, n_groups=5):
    """分组回测，观察单调性"""
    group_labels = []
    group_returns = []
    for date in factor.index:
        factor_t = factor.loc[date].dropna()
        ret_t = return_forward.loc[date].loc[factor_t.index]
        groups = pd.qcut(factor_t, n_groups, labels=False)
        for g in range(n_groups):
            group_labels.append((date, g))
            group_returns.append(ret_t[groups == g].mean())
    return group_labels, group_returns
```

**通过标准**:
- Top-Bottom多空年化 > 0
- 分组收益单调递增/递减
- Top组显著跑赢等权基准

### Step 3: 距离相关性检验 (补充)

```python
import dcor

def distance_correlation(factor, forward_return):
    """计算距离相关性，捕获非线性关系"""
    valid = factor.notna() & forward_return.notna()
    return dcor.distance_correlation(
        factor[valid].values, 
        forward_return[valid].values
    )
```

**何时使用**: 当传统Rank IC接近0但分组回测显示Top和Bottom有差异时
**通过标准**: 距离相关性 > 0.05 且显著

### Step 4: 相关性去重

```python
def factor_correlation_check(new_factor, existing_factors):
    """检验新因子与已有因子的相关性"""
    for name, existing in existing_factors.items():
        # 因子值相关性
        value_corr = new_factor.corr(existing)
        if abs(value_corr) > 0.5:
            print(f"WARNING: 与{name}因子值相关={value_corr:.3f}")
        # 收益率相关性
        ret_corr = new_factor.group_returns.corr(existing.group_returns)
        if abs(ret_corr) > 0.3:
            print(f"WARNING: 与{name}收益相关={ret_corr:.3f}")
```

**通过标准**: 因子值相关性 < 0.5，收益率相关性 < 0.3

---

## 检验报告模板

```markdown
## 因子: [名称]

### 经济逻辑
[用1-2句话解释为什么这个因子应该能预测收益]

### IC分析
| 指标 | 数值 | 判定 |
|------|------|------|
| Rank IC均值 | 0.0X | ✅/❌ |
| IR | 0.XX | ✅/❌ |
| IC t值 | X.X | ✅/❌ |
| IC胜率 | XX% | ✅/❌ |

### 分组回测
| 分组 | 年化收益 | 夏普 | 最大回撤 |
|------|---------|------|---------|
| Top | XX% | X.XX | XX% |
| ... | ... | ... | ... |
| Bottom | XX% | X.XX | XX% |
| Top-Bottom | XX% | X.XX | XX% |

### 稳健性
- 时间段分段: N/3段通过
- 行业中性: ✅/❌
- 市值中性: ✅/❌

### 判定
[通过/不通过/需要进一步研究]
```
