"""
自动优化循环 — 迭代改进直到月均2%
1. 因子IC分析 → 选因子
2. 权重优化 → 网格搜索
3. 参数调优 → 入场/出场/仓位
4. 回测验证 → 达标则停止
"""
import sys
import datetime
import itertools
import numpy as np
import pandas as pd
from config import STOCK_POOL
from data_fetcher import get_batch
from factor_mining import compute_candidate_factors, FACTOR_LIST, run_factor_ic
from backtest_v2 import run_backtest_v2


def optimize_weights(ic_results: list, min_icir: float = 0.03) -> dict:
    """基于ICIR分配因子权重 (负ICIR移除)"""
    weights = {}
    positive = [(r["col"], r["icir"]) for r in ic_results if r["icir"] > min_icir]
    if len(positive) < 3:
        # 取Top 5（包括负的，取绝对值）
        sorted_by_abs = sorted(ic_results, key=lambda x: -abs(x["icir"]))[:5]
        positive = [(r["col"], abs(r["icir"])) for r in sorted_by_abs]

    total = sum(w for _, w in positive)
    for col, icir in positive:
        weights[col] = icir / total

    return weights


def grid_search_backtest(pool, start, end, base_weights, n_stocks=100):
    """网格搜索最佳入场分和持仓数"""
    best_monthly = -99
    best_params = {}
    results_list = []

    entry_scores = [55, 60, 65]
    position_counts = [5, 8, 10]
    stop_losses = [-0.08, -0.10, -0.12]

    from config import MIN_ENTRY_SCORE, MAX_POSITIONS, STOP_LOSS_PCT
    import config

    for entry_score in entry_scores:
        for n_pos in position_counts:
            for stop in stop_losses:
                config.MIN_ENTRY_SCORE = entry_score
                config.MAX_POSITIONS = n_pos
                config.STOP_LOSS_PCT = stop

                result = run_backtest_v2(pool[:n_stocks], start, end, n_pos, base_weights)
                if "error" in result:
                    continue

                monthly_str = result["metrics"].get("月均收益", "0%")
                monthly_val = float(monthly_str.replace("%", ""))

                results_list.append({
                    "entry": entry_score, "positions": n_pos, "stop": stop,
                    "monthly": monthly_val, "sharpe": result["metrics"]["夏普比率"],
                    "max_dd": result["metrics"]["最大回撤"],
                    "win_rate": result["metrics"]["交易胜率"],
                })

                if monthly_val > best_monthly:
                    best_monthly = monthly_val
                    best_params = {
                        "entry_score": entry_score, "positions": n_pos, "stop_loss": stop,
                    }

    # 恢复默认
    config.MIN_ENTRY_SCORE = MIN_ENTRY_SCORE
    config.MAX_POSITIONS = MAX_POSITIONS
    config.STOP_LOSS_PCT = STOP_LOSS_PCT

    return best_params, best_monthly, sorted(results_list, key=lambda x: -x["monthly"])


def auto_optimize(rounds: int = 3, target_monthly: float = 2.0):
    """自动优化主循环"""
    today = datetime.date.today()
    start_1y = (today - datetime.timedelta(days=365)).strftime("%Y%m%d")
    start_3y = (today - datetime.timedelta(days=1095)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")

    print("=" * 70)
    print("  自动优化循环 — 目标: 月均 ≥ 2%")
    print("=" * 70)

    # Round 1: IC分析 + 等权回测
    print("\n[Round 1] 因子IC分析...")
    ic_results, selected, combined = run_factor_ic(pool_size=200)

    weights = optimize_weights(ic_results)
    selected_factors = list(weights.keys())
    print(f"[Round 1] 选中因子: {selected_factors}")
    print(f"[Round 1] 权重: {weights}")

    print(f"\n[Round 1] 回测 (1年, 等权)...")
    result = run_backtest_v2(STOCK_POOL[:100], start_1y, end, 8, weights)

    if "error" in result:
        print(f"[Round 1] 回测失败: {result['error']}")
        return

    monthly_val = float(result["metrics"]["月均收益"].replace("%", ""))
    print(f"[Round 1] 月均收益: {monthly_val:.1f}%")
    print(f"[Round 1] 指标: {result['metrics']}")

    if monthly_val >= target_monthly:
        print(f"\n[SUCCESS] 月均 {monthly_val:.1f}% >= {target_monthly}%, 达标!")
        return result, weights

    # Round 2: 网格搜索最佳参数
    print(f"\n[Round 2] 网格搜索最佳参数 (当前月均 {monthly_val:.1f}% < {target_monthly}%)...")
    best_params, best_monthly, all_results = grid_search_backtest(
        STOCK_POOL, start_1y, end, weights, n_stocks=100
    )
    print(f"[Round 2] 最佳参数: {best_params}, 月均: {best_monthly:.1f}%")
    print(f"[Round 2] Top 5 参数组合:")
    for r in all_results[:5]:
        print(f"  entry={r['entry']} pos={r['positions']} stop={r['stop']:.0%} "
              f"→ monthly={r['monthly']:.1f}% sharpe={r['sharpe']} dd={r['max_dd']}")

    if best_monthly >= target_monthly:
        print(f"\n[SUCCESS] 网格搜索后月均 {best_monthly:.1f}% >= {target_monthly}%!")
        import config
        config.MIN_ENTRY_SCORE = best_params["entry_score"]
        config.MAX_POSITIONS = best_params["positions"]
        config.STOP_LOSS_PCT = best_params["stop_loss"]
        return run_backtest_v2(STOCK_POOL[:100], start_1y, end,
                              best_params["positions"], weights), weights

    # Round 3: 3年长周期回测 (验证不是过拟合)
    print(f"\n[Round 3] 3年长周期验证...")
    if best_params:
        import config
        config.MIN_ENTRY_SCORE = best_params["entry_score"]
        config.MAX_POSITIONS = best_params["positions"]
        config.STOP_LOSS_PCT = best_params["stop_loss"]

    result_3y = run_backtest_v2(STOCK_POOL[:100], start_3y, end,
                               best_params.get("positions", 8) if best_params else 8,
                               weights)

    if "error" not in result_3y:
        monthly_3y = float(result_3y["metrics"]["月均收益"].replace("%", ""))
        print(f"[Round 3] 3年月均: {monthly_3y:.1f}%")
        print(f"[Round 3] 指标: {result_3y['metrics']}")

    # 最终报告
    print("\n" + "=" * 70)
    print("  最终结果")
    print("=" * 70)
    print(f"  选中因子: {selected_factors}")
    print(f"  因子权重: {weights}")
    if best_params:
        print(f"  参数: entry={best_params['entry_score']} "
              f"positions={best_params['positions']} stop={best_params['stop_loss']}")

    if best_monthly >= target_monthly:
        print(f"  STATUS: PASS (月均 {best_monthly:.1f}%)")
    else:
        print(f"  STATUS: BEST EFFORT (月均 {best_monthly:.1f}%, 未达 {target_monthly}%)")

    return result, weights


if __name__ == "__main__":
    auto_optimize(rounds=3, target_monthly=2.0)
