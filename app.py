"""
选股系统主面板 — Streamlit
功能：一键扫盘、综合排名、历史回测、因子透视
"""
import datetime
import time
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import STOCK_POOL, FACTOR_WEIGHTS, MAX_POSITIONS, STOP_LOSS_PCT
from data_fetcher import get_daily, get_batch
from strategy_v2 import rank_stocks_v2, compute_all_factors, compute_composite, DEFAULT_WEIGHTS
from strategy_v3 import rank_stocks_v3
from backtest_v3 import run_backtest_v3
from backtest_v4 import run_backtest_v4
from backtest_v2 import backtest_single_v2
from market_regime import detect_regime

st.set_page_config(
    page_title="龙头选股系统 V4", page_icon="🔍", layout="wide"
)
st.title("🔍 龙头选股系统 V4 — 市场自适应 · 月度轮动")
st.caption("核心升级：市场宽度动态仓位 + ICIR优化因子 + 截面百分位排名。目标：月均2%+")

# ==================== 侧边栏 ====================
st.sidebar.header("⚙️ 参数配置")

today = datetime.date.today()
start_date = st.sidebar.text_input(
    "数据起始日", value=(today - datetime.timedelta(days=500)).strftime("%Y%m%d")
)
end_date = st.sidebar.text_input(
    "数据截止日", value=today.strftime("%Y%m%d")
)

scan_size = st.sidebar.slider("扫盘范围 (只)", 20, len(STOCK_POOL), 500, 50)
top_n = st.sidebar.slider("推荐买入数量", 3, 15, MAX_POSITIONS)

st.sidebar.divider()
st.sidebar.caption(f"股票池: {len(STOCK_POOL)} 只龙头股")
st.sidebar.caption("数据源: Yahoo Finance")
st.sidebar.caption("调仓频率: 每周")

# ==================== Tab 结构 ====================
tab1, tab2, tab3 = st.tabs(["🔎 选股雷达", "📈 历史回测", "📊 单股诊断"])

# ==================== Tab 1: 选股雷达 ====================
with tab1:
    st.subheader("🔎 一键扫盘 — 综合评分排名")

    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button("🚀 开始扫盘", type="primary", use_container_width=True):
            st.session_state["scan_triggered"] = True

    if st.session_state.get("scan_triggered"):
        pool = STOCK_POOL[:scan_size]

        with st.spinner(f"正在扫描 {len(pool)} 只股票..."):
            progress_bar = st.progress(0)
            status_text = st.empty()

            def update_progress(current, total, sym):
                progress_bar.progress(
                    (current + 1) / total,
                    text=f"({current + 1}/{total}) {sym}",
                )
                status_text.text(f"正在分析: {sym}")

            stock_data = get_batch(pool, start_date, end_date, update_progress)

            status_text.text(f"✅ 数据加载完成，有效股票: {len(stock_data)} 只")
            progress_bar.empty()

            if stock_data:
                st.session_state["stock_data"] = stock_data
                # V2 ranking
                rank_df = rank_stocks_v2(stock_data, DEFAULT_WEIGHTS)
                st.session_state["rank_df"] = rank_df

                # Market regime detection
                latest_date = max(df.index[-1] for df in stock_data.values())
                regime = detect_regime(stock_data, latest_date)
                st.session_state["regime"] = regime

                st.session_state["scan_done"] = True
            else:
                st.error("无法获取有效数据，请检查网络连接后重试。")
                st.session_state["scan_done"] = False

    # 显示结果
    if st.session_state.get("scan_done") and "rank_df" in st.session_state:
        rank_df = st.session_state["rank_df"]

        st.divider()

        # 核心指标卡片
        c1, c2, c3, c4 = st.columns(4)
        total_scanned = len(rank_df)
        c1.metric("有效股票数", total_scanned)
        buy_candidates = rank_df[rank_df["综合得分"] >= 50]
        c2.metric("≥50分 (建议关注)", len(buy_candidates))
        avg_score = rank_df["综合得分"].mean()
        c3.metric("平均得分", f"{avg_score:.1f}")
        c4.metric("最高得分", f'{rank_df["综合得分"].iloc[0]:.1f}')

        # Market regime indicator
        if "regime" in st.session_state:
            regime = st.session_state["regime"]
            st.divider()
            rc1, rc2, rc3, rc4, rc5 = st.columns(5)
            rc1.metric("市场状态", regime["regime_label"])
            rc2.metric("市场宽度", f'{regime["breadth"]:.1%}')
            rc3.metric("趋势权重", f'{regime["trend_weight"]:.0%}')
            rc4.metric("防御等级", f'{regime["defense_level"]:.0%}')
            rc5.metric("波动环境", regime["vol_regime"])

        st.divider()

        # Top推荐
        st.subheader(f"🏆 综合评分 TOP {top_n} (建议关注)")
        top_picks = rank_df.head(top_n).copy()
        top_picks["建议操作"] = top_picks["综合得分"].apply(
            lambda x: "🟢 强烈推荐" if x >= 75 else ("🔵 关注" if x >= 60 else "⚪ 观望")
        )

        # 格式化价格列
        for col in ["现价", "MA20", "MA60"]:
            if col in top_picks.columns:
                top_picks[col] = top_picks[col].apply(lambda x: f"{x:.2f}")

        st.dataframe(
            top_picks[
                [
                    "股票代码",
                    "综合得分",
                    "建议操作",
                    "趋势得分",
                    "动量得分",
                    "量价得分",
                    "回踩得分",
                    "现价",
                    "MA20",
                    "MA60",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        # 因子分布图
        st.subheader("📊 因子得分分布")
        factor_cols = ["趋势得分", "动量得分", "量价得分", "相对强度", "回踩得分", "波动得分"]
        if all(c in rank_df.columns for c in factor_cols):
            fig = go.Figure()
            for col in factor_cols:
                fig.add_trace(go.Box(y=rank_df[col], name=col, boxpoints="outliers"))
            fig.update_layout(
                height=400,
                template="plotly_white",
                title="各因子得分分布 (盒须图)",
            )
            st.plotly_chart(fig, use_container_width=True)

        # 因子相关性热力图
        st.subheader("🔗 因子相关性")
        corr_df = rank_df[factor_cols].corr()
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=corr_df.values,
                x=corr_df.columns,
                y=corr_df.columns,
                text=np.round(corr_df.values, 2),
                texttemplate="%{text}",
                colorscale="RdBu_r",
                zmid=0,
            )
        )
        fig_heat.update_layout(height=450, template="plotly_white")
        st.plotly_chart(fig_heat, use_container_width=True)

        # 完整排名
        with st.expander("📋 查看完整排名 (所有股票)"):
            display_df = rank_df.copy()
            display_df["现价"] = display_df["现价"].apply(lambda x: f"{x:.2f}")
            display_df["MA20"] = display_df["MA20"].apply(lambda x: f"{x:.2f}")
            display_df["MA60"] = display_df["MA60"].apply(lambda x: f"{x:.2f}")
            st.dataframe(display_df, use_container_width=True)

# ==================== Tab 2: 历史回测 ====================
with tab2:
    st.subheader("📈 历史回测")

    st.info(
        "回测模拟：每周一根据多因子评分选出Top N股票，等权买入，持有一周后重新评估。"
        "含交易成本（佣金0.025%双边 + 印花税0.05%卖出 + 滑点0.1%）。"
    )

    bt_start = st.text_input(
        "回测起始日",
        value=(today - datetime.timedelta(days=365)).strftime("%Y%m%d"),
        key="bt_start",
    )
    bt_end = st.text_input(
        "回测截止日", value=today.strftime("%Y%m%d"), key="bt_end"
    )
    bt_pool_size = st.slider(
        "回测股票池大小", 10, 200, 100, 10, key="bt_pool"
    )

    bt_method = st.radio("回测策略", ["V4 增强月度轮动(推荐)", "V3 原始月度轮动"], horizontal=True)

    if st.button("Run Backtest", type="primary", key="run_bt"):
        pool = STOCK_POOL[:bt_pool_size]

        with st.spinner("Running backtest (this may take a few minutes)..."):
            if "V4" in bt_method:
                result = run_backtest_v4(pool, bt_start, bt_end)
            else:
                result = run_backtest_v3(pool, bt_start, bt_end, 15, DEFAULT_WEIGHTS)

        if result:
            if "error" in result:
                st.error(result["error"])
                st.session_state.pop("bt_result", None)
            else:
                st.session_state["bt_result"] = result
        else:
            st.error("No data returned. Try a larger stock pool or wider date range.")

    if "bt_result" in st.session_state:
        result = st.session_state["bt_result"]
        metrics = result["metrics"]

        st.divider()

        # 核心指标
        cols = st.columns(4)
        cols[0].metric("累计收益率", metrics["累计收益率"])
        cols[1].metric("最大回撤", metrics["最大回撤"])
        cols[2].metric("夏普比率", metrics["夏普比率"])
        cols[3].metric("卡尔玛比率", metrics["卡尔玛比率"])

        cols2 = st.columns(4)
        cols2[0].metric("周胜率", metrics.get("周胜率", "N/A"))
        cols2[1].metric("交易胜率", metrics.get("交易胜率", "N/A"))
        cols2[2].metric("总交易次数", metrics.get("总交易次数", "N/A"))
        cols2[3].metric("平均单笔收益", metrics.get("平均单笔收益", metrics.get("平均单笔", "N/A")))

        # Additional V4 metrics
        if "盈亏比" in metrics:
            cols3 = st.columns(4)
            cols3[0].metric("盈亏比", metrics["盈亏比"])
            cols3[1].metric("月胜率", metrics.get("月胜率", "N/A"))
            cols3[2].metric("平均宽度", metrics.get("平均宽度", "N/A"))
            cols3[3].metric("回测月数", metrics.get("回测月数", "N/A"))

        st.divider()

        # 资金曲线图
        eq_df = result["equity_curve"]
        if not eq_df.empty:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                row_heights=[0.7, 0.3],
            )

            # 资金曲线
            fig.add_trace(
                go.Scatter(
                    x=eq_df["日期"],
                    y=eq_df["组合净值"],
                    mode="lines",
                    name="组合净值",
                    line=dict(color="#2563eb", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(37,99,235,0.1)",
                ),
                row=1,
                col=1,
            )

            # 初始资金线
            fig.add_hline(
                y=1_000_000,
                line_dash="dash",
                line_color="gray",
                opacity=0.5,
                row=1,
                col=1,
            )

            # 回撤曲线
            peak = eq_df["组合净值"].cummax()
            dd = (eq_df["组合净值"] - peak) / peak * 100
            fig.add_trace(
                go.Scatter(
                    x=eq_df["日期"],
                    y=dd,
                    mode="lines",
                    name="回撤%",
                    line=dict(color="#dc2626", width=1),
                    fill="tozeroy",
                    fillcolor="rgba(220,38,38,0.15)",
                ),
                row=2,
                col=1,
            )
            fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)

            fig.update_layout(
                height=650,
                template="plotly_white",
                title="资金曲线 & 回撤",
                showlegend=True,
            )
            fig.update_yaxes(title_text="组合净值 (¥)", row=1, col=1)
            fig.update_yaxes(title_text="回撤 (%)", row=2, col=1)
            st.plotly_chart(fig, use_container_width=True)

        # 交易记录
        trades_df = result["trade_log"]
        if not trades_df.empty:
            with st.expander(f"📝 查看全部交易记录 ({len(trades_df)} 笔)"):
                st.dataframe(trades_df, use_container_width=True)

# ==================== Tab 3: 单股诊断 ====================
with tab3:
    st.subheader("📊 单股因子深度诊断")

    single_sym = st.text_input("输入股票代码", value="600519", key="single_sym")

    if st.button("🔬 诊断", type="primary", key="diagnose"):
        with st.spinner(f"正在分析 {single_sym} ..."):
            df = get_daily(single_sym, start_date, end_date, use_cache=True)

        if df.empty or len(df) < 60:
            st.error(f"数据不足（需要至少60天），{single_sym} 可能停牌或数据缺失。")
        else:
            df_ind = compute_all_factors(df)
            composite = compute_composite(df_ind, DEFAULT_WEIGHTS).iloc[-1]
            last = df_ind.iloc[-1]

            # Core metrics
            st.subheader(f"{single_sym} 诊断结果")

            # 使用V3集成评分
            from strategy_v3 import ensemble_score, score_stock_v1, score_stock_v2
            regime = detect_regime({single_sym: df}, df.index[-1])
            ens_z = ensemble_score(df, regime)
            s_v1 = score_stock_v1(df)
            s_v2 = score_stock_v2(df)

            cols = st.columns(4)
            cols[0].metric("V3集成得分", f"{ens_z:.4f}")
            cols[1].metric("V1趋势得分", f"{s_v1:.1f}")
            cols[2].metric("V2反转得分", f"{s_v2:.4f}")
            cols[3].metric("最新收盘价", f'{df["Close"].iloc[-1]:.2f}')

            cols2 = st.columns(4)
            if "MA20" in df_ind.columns:
                cols2[0].metric("MA20偏离", f'{(df["Close"].iloc[-1] / df_ind.get("MA20", pd.Series([1])).iloc[-1] - 1) * 100:.1f}%')
            if "MA60" in df_ind.columns:
                cols2[1].metric("MA60偏离", f'{(df["Close"].iloc[-1] / df_ind.get("MA60", pd.Series([1])).iloc[-1] - 1) * 100:.1f}%')
            cols2[2].metric("市场状态", regime["regime_label"])
            cols2[3].metric("市场宽度", f'{regime["breadth"]:.1%}')

            st.divider()

            # Factor weights bar
            st.subheader("因子权重 (ICIR优化)")
            w_df = pd.DataFrame({
                "因子": list(DEFAULT_WEIGHTS.keys()),
                "权重": [f"{v*100:.1f}%" for v in DEFAULT_WEIGHTS.values()]
            })
            st.dataframe(w_df, use_container_width=True, hide_index=True)

            # ---- 单股回测 ----
            bt_result = backtest_single_v2(df)

            # K线图 + 买卖点标记
            st.subheader("📈 历史回测 & 买卖信号")
            show_days = min(250, len(df_ind))
            plot_df = df_ind.tail(show_days)

            fig_k = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.5, 0.25, 0.25],
            )

            # K线 + MA
            fig_k.add_trace(
                go.Candlestick(
                    x=plot_df.index,
                    open=plot_df["Open"],
                    high=plot_df["High"],
                    low=plot_df["Low"],
                    close=plot_df["Close"],
                    name="K线",
                    showlegend=True,
                ),
                row=1, col=1,
            )
            for ma, color, name in [
                ("MA20", "#ef4444", "MA20"),
                ("MA60", "#22c55e", "MA60"),
            ]:
                if ma in plot_df.columns:
                    fig_k.add_trace(
                        go.Scatter(
                            x=plot_df.index, y=plot_df[ma],
                            mode="lines", line=dict(color=color, width=1.5), name=name,
                        ),
                        row=1, col=1,
                    )

            # 买入标记: 绿色向上三角
            buy_dates = [m[0] for m in bt_result["buy_markers"] if m[0] in plot_df.index]
            buy_prices = [m[1] for m in bt_result["buy_markers"] if m[0] in plot_df.index]
            if buy_dates:
                fig_k.add_trace(
                    go.Scatter(
                        x=buy_dates, y=buy_prices,
                        mode="markers",
                        marker=dict(symbol="triangle-up", size=14, color="#22c55e",
                                    line=dict(color="white", width=1)),
                        name="买入",
                    ),
                    row=1, col=1,
                )

            # 卖出标记: 红色向下三角
            sell_dates = [m[0] for m in bt_result["sell_markers"] if m[0] in plot_df.index]
            sell_prices = [m[1] for m in bt_result["sell_markers"] if m[0] in plot_df.index]
            if sell_dates:
                fig_k.add_trace(
                    go.Scatter(
                        x=sell_dates, y=sell_prices,
                        mode="markers",
                        marker=dict(symbol="triangle-down", size=14, color="#ef4444",
                                    line=dict(color="white", width=1)),
                        name="卖出",
                    ),
                    row=1, col=1,
                )

            # 成交量
            vol_colors = [
                "#ef4444" if plot_df["Close"].iloc[i] >= plot_df["Open"].iloc[i] else "#22c55e"
                for i in range(len(plot_df))
            ]
            fig_k.add_trace(
                go.Bar(x=plot_df.index, y=plot_df["Volume"], name="成交量",
                       marker=dict(color=vol_colors, opacity=0.5)),
                row=2, col=1,
            )

            # 综合得分曲线
            score_dates = [s[0] for s in bt_result["score_series"] if s[0] in plot_df.index]
            score_vals = [s[1] for s in bt_result["score_series"] if s[0] in plot_df.index]
            if score_dates:
                fig_k.add_trace(
                    go.Scatter(
                        x=score_dates, y=score_vals,
                        mode="lines", line=dict(color="#6366f1", width=1.5),
                        name="综合得分", fill="tozeroy", fillcolor="rgba(99,102,241,0.1)",
                    ),
                    row=3, col=1,
                )
                # 买入阈值线
                fig_k.add_hline(y=55, line_dash="dash", line_color="gray",
                                opacity=0.5, row=3, col=1, annotation_text="买入线(55)")

            fig_k.update_layout(
                height=750,
                template="plotly_white",
                xaxis_rangeslider_visible=False,
                title=f"{single_sym} 历史回测 — 买卖信号 & 得分走势",
                hovermode="x unified",
            )
            fig_k.update_yaxes(title_text="价格", row=1, col=1)
            fig_k.update_yaxes(title_text="成交量", row=2, col=1)
            fig_k.update_yaxes(title_text="综合得分", row=3, col=1, range=[0, 100])
            st.plotly_chart(fig_k, use_container_width=True)

            # 回测指标
            st.divider()
            st.subheader("📊 单股回测统计")
            m = bt_result["metrics"]
            if m:
                cols = st.columns(6)
                cols[0].metric("交易次数", m.get("总交易次数", 0))
                cols[1].metric("累计收益", m.get("累计收益率", "0%"))
                cols[2].metric("胜率", m.get("胜率", "0%"))
                cols[3].metric("平均单笔", m.get("平均单笔", "0%"))
                cols[4].metric("盈利次数", m.get("盈利次数", 0))
                cols[5].metric("亏损次数", m.get("亏损次数", 0))

            # 交易明细
            trades = bt_result["trades"]
            if trades:
                with st.expander(f"📝 历史交易明细 ({len(trades)} 笔)"):
                    trades_df = pd.DataFrame(trades)
                    st.dataframe(trades_df, use_container_width=True, hide_index=True)
            else:
                st.caption("该时间段内无符合条件的买入信号（得分均低于55）")
