# Skill: 因子处理标准Pipeline

> 基于Puppy方法论 — 去极值→中性化→标准化四步法

---

## 标准处理流程

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def factor_processing_pipeline(
    factor_raw,      # Series: 原始因子值 (截面)
    industry,        # Series: 行业分类
    market_cap,      # Series: 对数市值
    n_dm=5           # 去极值倍数
):
    """
    因子处理四步法:
    1. 缺失值填充 (行业均值)
    2. 去极值 (中位数去极值法)
    3. 中性化 (行业+市值回归取残差)
    4. 标准化 (Z-Score)
    """
    
    # Step 1: 缺失值填充
    factor = factor_raw.copy()
    industry_mean = factor.groupby(industry).transform('mean')
    factor = factor.fillna(industry_mean)
    # 如果还有缺失(整个行业都缺失), 用全局均值
    factor = factor.fillna(factor.mean())
    
    # Step 2: 去极值 (MAD法)
    median = factor.median()
    mad = (factor - median).abs().median()  # Median Absolute Deviation
    upper = median + n_dm * mad
    lower = median - n_dm * mad
    factor = factor.clip(lower=lower, upper=upper)
    
    # Step 3: 中性化
    X = pd.DataFrame({
        'log_mcap': market_cap,
    })
    # 加入行业哑变量
    industry_dummies = pd.get_dummies(industry, drop_first=True)
    X = pd.concat([X, industry_dummies], axis=1)
    X = X.fillna(0)  # 处理可能的缺失值
    
    # 回归取残差
    valid = factor.notna() & X.notna().all(axis=1)
    reg = LinearRegression()
    reg.fit(X[valid], factor[valid])
    factor[valid] = factor[valid] - reg.predict(X[valid])
    
    # Step 4: Z-Score标准化
    factor = (factor - factor.mean()) / factor.std()
    
    return factor
```

---

## 各步骤的注意事项

### 缺失值处理

| 方法 | 适用场景 | 风险 |
|------|---------|------|
| 行业均值填充 | 大部分情况 | 行业内缺失多时不稳定 |
| 全局中位数填充 | 行业分类不可靠时 | 丢失行业信息 |
| 前值填充(时间序列) | 财务报表类因子 | 可能引入未来数据！慎用！ |
| 填0 | 缺失意味着"无" | 影响均值和方差 |

### 去极值

```
MAD法 vs 分位数法:
- MAD (中位数去极值): 更鲁棒, 不受极端值的极端值影响
- 分位数 (1%/99%): 简单易懂, 但选择分位数阈值是主观的
- 标准差法 (mean±3σ): 不推荐！极值影响均值和标准差本身
```

**Puppy推荐**: `median ± 5×MAD` 作为默认设置

### 中性化

```
为什么要中性化?
- 行业中性化: 避免因子只是"行业暴露的代理"
- 市值中性化: 避免因子只是"大小盘暴露的代理"

本质: 提取因子的"独特信息"，剥离已知系统风险的贡献
```

**常见错误**: 中性化后IC下降 → 说明原来的IC有一部分来自行业/市值暴露，不完全是因子的Alpha

### 标准化

```
Z-Score vs Min-Max vs Rank:
- Z-Score: 保留分布形态，适合回归类模型
- Min-Max: 压缩到[0,1]，分布可能变形
- Rank分位数: 完全放弃数值信息，但最鲁棒
```

---

## 处理效果检查清单

```python
def check_processing(factor_raw, factor_processed):
    """处理后的因子质量检查"""
    
    print("=== 因子处理检查 ===")
    
    # 1. 缺失值
    na_pct = factor_processed.isna().mean() * 100
    print(f"缺失率: {na_pct:.1f}% {'✅' if na_pct < 5 else '❌'}")
    
    # 2. 极值
    skew = factor_processed.skew()
    print(f"偏度: {skew:.2f} {'✅' if abs(skew) < 2 else '⚠️'}")
    kurt = factor_processed.kurtosis()
    print(f"峰度: {kurt:.2f} {'✅' if kurt < 5 else '⚠️'}")
    
    # 3. 覆盖度
    coverage = factor_processed.notna().mean() * 100
    print(f"覆盖度: {coverage:.1f}%")
    
    # 4. 与原值的相关性
    corr = factor_raw.corr(factor_processed)
    print(f"与原因子相关性: {corr:.3f} (不应太低)")
    
    return factor_processed
```

---

## 批量处理模板

```python
def batch_process_factors(factor_dict, industry, market_cap):
    """批量处理多个因子"""
    processed = {}
    for name, factor in factor_dict.items():
        try:
            processed[name] = factor_processing_pipeline(
                factor, industry, market_cap
            )
            print(f"✅ {name}: 处理完成")
        except Exception as e:
            print(f"❌ {name}: 处理失败 - {e}")
    return processed
```
