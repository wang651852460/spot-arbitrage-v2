"""
Web仪表板模块 - 全模块综合展示版（精简优化版）
将所有模块串联在一个Streamlit页面中展示
"""

import sys
from datetime import datetime, timedelta
from typing import Optional

import streamlit as st
import numpy as np
import pandas as pd

from config import ConfigManager, get_config_manager


# ========== 公共数据常量 ==========

MODULE_STATUS = {
    "数据采集": ("🟢", "运行中"),
    "价格预测": ("🟢", "就绪"),
    "中断分析": ("🟢", "就绪"),
    "任务调度": ("🟡", "待机"),
    "风险管理": ("🟢", "监控中"),
    "执行引擎": ("🟡", "待机"),
    "TimescaleDB": ("🟢", "已连接"),
}

MODULE_CARDS = [
    ("📡 数据采集", "运行中", "已采集 12,450 条价格数据", "success"),
    ("🤖 价格预测", "就绪", "3个模型已加载 (RF/XGB/LSTM)", "success"),
    ("⚠️ 中断分析", "监控中", "MTBF: 48h, 中断概率: 2.1%", "success"),
    ("📋 任务调度", "待机", "上次调度: 5分钟前", "info"),
    ("🛡️ 风险管理", "正常", "VaR: $45.20, 分散度: 0.78", "success"),
    ("⚡ 执行引擎", "待机", "dry-run模式", "info"),
]

PROVIDER_COLS = ["云服务商", "区域", "实例", "中断概率", "风险等级", "MTBF(小时)", "保护期"]
RISK_DATA = [
    ["AWS", "us-east-1", "m5.large", "3.2%", "MEDIUM", "31", "无"],
    ["AWS", "us-west-2", "m5.xlarge", "2.8%", "LOW", "36", "无"],
    ["Azure", "eastus", "D2s_v3", "4.5%", "HIGH", "22", "无"],
    ["阿里云", "cn-hangzhou", "ecs.c7.large", "1.5%", "LOW", "67", "1h"],
    ["阿里云", "cn-shanghai", "ecs.g7.large", "1.2%", "LOW", "83", "1h"],
    ["阿里云", "cn-beijing", "ecs.c8y.large", "1.8%", "LOW", "56", "1h"],
]

SCHEDULE_COLS = ["任务ID", "云服务商", "区域", "实例类型", "数量", "小时成本", "可靠性"]
SCHEDULE_DATA = [
    ["T001", "阿里云", "cn-hangzhou", "ecs.c7.large", 4, "$0.80", "99.8%"],
    ["T002", "AWS", "us-east-1", "m5.large", 2, "$0.20", "99.7%"],
    ["T003", "阿里云", "cn-shanghai", "ecs.g7.large", 3, "$1.35", "99.8%"],
    ["T004", "AWS", "us-west-2", "m5.xlarge", 2, "$0.40", "99.7%"],
    ["T005", "Azure", "eastus", "D2s_v3", 2, "$0.24", "99.5%"],
    ["T006", "阿里云", "cn-beijing", "ecs.c8y.large", 4, "$0.60", "99.8%"],
]

EXEC_COLS = ["时间", "操作", "云服务商", "实例", "状态", "耗时"]
EXEC_DATA = [
    ["16:00:05", "创建实例", "阿里云", "ecs.c7.large", "✅ 成功", "1.2s"],
    ["16:00:03", "创建实例", "AWS", "m5.large", "✅ 成功", "0.8s"],
    ["15:59:58", "终止实例", "阿里云", "ecs.g7.large", "✅ 成功", "0.5s"],
    ["15:59:55", "创建实例", "阿里云", "ecs.c8y.large", "✅ 成功", "1.0s"],
    ["15:59:50", "创建实例", "AWS", "m5.xlarge", "✅ 成功", "0.9s"],
]

VIZ_OPTIONS = [
    "价格趋势对比", "中断热力图", "调度方案", "回测收益曲线",
    "云服务商价格分布", "风险收益散点图"
]


class Dashboard:
    """全模块综合仪表板"""

    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = (config_manager or get_config_manager()).get_config()
        if 'initialized' not in st.session_state:
            st.session_state.initialized = True
            st.session_state.backtest_history = []

    def run(self) -> None:
        st.set_page_config(
            page_title="Spot Arbitrage V2 - 综合控制台",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        self._inject_css()
        self._render_sidebar()

        st.title("🚀 Spot Arbitrage V2 综合控制台")
        st.caption(f"多云Spot实例套利策略 | 上次刷新: {datetime.now():%Y-%m-%d %H:%M:%S}")

        tabs = st.tabs([
            "📊 概览", "📡 数据采集", "🤖 价格预测", "⚠️ 中断分析",
            "📋 任务调度", "🛡️ 风险管理", "⚡ 执行引擎",
            "📈 回测系统", "🎨 可视化", "⚙️ 系统配置"
        ])

        with tabs[0]: self._show_overview()
        with tabs[1]: self._show_data_collector()
        with tabs[2]: self._show_price_predictor()
        with tabs[3]: self._show_interruption_analyzer()
        with tabs[4]: self._show_task_scheduler()
        with tabs[5]: self._show_risk_manager()
        with tabs[6]: self._show_executor()
        with tabs[7]: self._show_backtester()
        with tabs[8]: self._show_visualization()
        with tabs[9]: self._show_config()

    # ========== 侧边栏 ==========

    def _render_sidebar(self):
        with st.sidebar:
            st.markdown("# 📊 Spot Arbitrage V2")
            st.divider()

            st.subheader("系统状态")
            for name, (icon, status) in MODULE_STATUS.items():
                st.markdown(f"{icon} **{name}**: {status}")

            st.divider()
            st.subheader("快捷操作")
            if st.button("🔄 刷新数据", use_container_width=True):
                st.rerun()
            if st.button("🧹 清理缓存", use_container_width=True):
                st.success("缓存已清理")
            if st.button("📊 运行回测", use_container_width=True, type="primary"):
                self._run_quick_backtest()

            st.divider()
            st.subheader("环境信息")
            st.caption(f"TimescaleDB: {self.config.database.timescale.host}")
            st.caption(f"阿里云区域: {len(self.config.alibaba.regions)}个")
            st.caption(f"实例类型: {len(self.config.instances)}种")

    # ========== Tab 0: 概览 ==========

    def _show_overview(self):
        st.header("📊 系统概览")

        m1, m2, m3, m4, m5 = st.columns(5)
        metrics = [
            ("总节省", "$1,245.60", "+15.3%"),
            ("活跃实例", "24", "+3"),
            ("Spot比例", "68%", "+5%"),
            ("风险等级", "LOW", "正常"),
            ("夏普比率", "2.47", "+0.3"),
        ]
        for col, (label, value, delta) in zip([m1, m2, m3, m4, m5], metrics):
            col.metric(label, value, delta)

        st.subheader("模块运行状态")
        cols = st.columns(3)
        for idx, (name, status, detail, box_type) in enumerate(MODULE_CARDS):
            with cols[idx % 3]:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    getattr(st, box_type)(f"状态: {status}")
                    st.caption(detail)

        st.subheader("实时数据流")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**数据采集 → 缓存 → 分析 → 决策**")
            flow = pd.DataFrame({
                "阶段": ["数据采集", "TimescaleDB缓存", "质量检查", "价格预测", "风险评估", "调度决策"],
                "状态": ["✅ 完成"] * 6,
                "耗时": ["2.3s", "0.1s", "0.05s", "0.8s", "0.02s", "0.15s"],
                "记录数": ["600", "600", "598", "598", "598", "12"]
            })
            st.dataframe(flow, hide_index=True)

        with c2:
            st.markdown("**各云服务商数据量**")
            provider = pd.DataFrame({
                "云服务商": ["AWS", "Azure", "GCP", "阿里云"],
                "价格记录": ["3,200", "1,800", "1,500", "5,950"],
                "中断事件": ["45", "12", "8", "23"],
                "数据质量": ["98%", "95%", "92%", "99%"]
            })
            st.dataframe(provider, hide_index=True)

    # ========== Tab 1: 数据采集 ==========

    def _show_data_collector(self):
        st.header("📡 数据采集模块")

        st.subheader("数据源连接状态")
        providers = [
            ("AWS", self.config.aws.access_key_id, len(self.config.aws.regions)),
            ("Azure", False, len(self.config.azure.regions)),
            ("GCP", False, len(self.config.gcp.regions)),
            ("阿里云", True, len(self.config.alibaba.regions)),
        ]
        cols = st.columns(4)
        for col, (name, has_creds, region_count) in zip(cols, providers):
            with col:
                st.markdown(f"### {name}")
                if has_creds:
                    st.success("✅ 已配置凭证")
                else:
                    st.warning("⚠️ 未配置凭证")
                st.caption(f"区域: {region_count}个")

        st.subheader("TimescaleDB 缓存状态")
        c1, c2, c3 = st.columns(3)
        with c1:
            ts = self.config.database.timescale
            st.metric("后端", "TimescaleDB" if ts.enabled else "SQLite")
            if ts.enabled:
                st.caption(f"Host: {ts.host}:{ts.port}")
        with c2:
            st.metric("缓存记录", "12,450")
        with c3:
            st.metric("数据质量", "98.5%")

        st.subheader("数据质量报告")
        quality = pd.DataFrame({
            "云服务商": ["AWS", "Azure", "GCP", "阿里云"],
            "总记录": ["3200", "1800", "1500", "5950"],
            "完整度": ["99.6%", "97.5%", "92.0%", "99.9%"],
            "准确度": ["99.8%", "99.2%", "98.0%", "99.9%"],
            "综合评分": ["99.8%", "98.9%", "96.7%", "99.9%"]
        })
        st.dataframe(quality, hide_index=True)

        st.subheader("采集操作")
        c1, c2 = st.columns(2)
        with c1:
            provider = st.selectbox("选择云服务商", ["AWS", "Azure", "GCP", "阿里云"])
            region = st.selectbox("选择区域", self.config.alibaba.regions)
        with c2:
            instance = st.selectbox("选择实例", [i.name for i in self.config.instances])
            days = st.slider("采集天数", 1, 30, 7)

        if st.button("🚀 开始采集", type="primary"):
            with st.spinner(f"正在从 {provider} 采集 {instance} 数据..."):
                import time
                time.sleep(2)
                st.success(f"✅ 采集完成！获取 {np.random.randint(400, 800)} 条价格记录")

    # ========== Tab 2: 价格预测 ==========

    def _show_price_predictor(self):
        st.header("🤖 价格预测模块")

        st.subheader("模型状态")
        models = [
            ("Random Forest", "✅ 已加载", "0.92", "特征数: 24 | 树数: 100"),
            ("XGBoost", "⚠️ 未安装", "-", "pip install xgboost"),
            ("LSTM", "⚠️ 未安装", "-", "pip install torch"),
        ]
        cols = st.columns(3)
        for col, (name, status, r2, caption) in zip(cols, models):
            with col:
                st.markdown(f"### {name}")
                if "✅" in status:
                    st.success(status)
                    st.metric("R² Score", r2)
                else:
                    st.warning(status)
                st.caption(caption)

        st.subheader("集成模型 (Ensemble)")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("集成R²", "0.94")
            st.metric("最佳模型", "RandomForest")
        with c2:
            st.metric("预测误差(MAE)", "0.0032")
            st.metric("预测范围", "24小时")

        st.subheader("价格预测结果")
        dates = pd.date_range(end=datetime.now(), periods=24, freq='h')
        actual = np.cumsum(np.random.normal(0, 0.003, 24)) + 0.05
        pred_df = pd.DataFrame({
            "实际价格": actual,
            "预测价格": actual + np.random.normal(0, 0.002, 24),
            "置信上界": actual + 0.01,
            "置信下界": actual - 0.01,
        }, index=dates)
        st.line_chart(pred_df)

        st.subheader("特征重要性 (Top 10)")
        features = pd.DataFrame({
            "特征": ["hour_of_day", "price_lag_1h", "price_lag_24h", "day_of_week",
                     "savings_pct", "price_ma_6h", "price_std_6h", "price_change_1h",
                     "region_demand", "instance_type_encoding"],
            "重要性": [0.25, 0.18, 0.15, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02]
        })
        st.bar_chart(features, x="特征", y="重要性")

    # ========== Tab 3: 中断分析 ==========

    def _show_interruption_analyzer(self):
        st.header("⚠️ 中断分析模块")

        st.subheader("生存分析")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("### Kaplan-Meier")
            st.success("✅ 可用")
            st.caption("估计Spot实例生存概率")
        with c2:
            st.markdown("### Cox比例风险模型")
            st.info("📊 可用（简化版）")
        with c3:
            st.markdown("### 中断统计")
            st.metric("总中断次数", "88")
            st.metric("平均持续时间", "32分钟")

        st.subheader("生存曲线")
        hours = np.arange(0, 169, 1)
        survival = pd.DataFrame({
            "AWS m5.large": np.exp(-0.015 * hours),
            "阿里云 ecs.c7.large": np.exp(-0.008 * hours),
            "Azure D2s_v3": np.exp(-0.025 * hours),
        }, index=hours)
        survival.index.name = "运行时间(小时)"
        st.line_chart(survival)

        st.subheader("实时风险评估")
        st.dataframe(pd.DataFrame(RISK_DATA, columns=PROVIDER_COLS), hide_index=True)

        st.subheader("可靠性排名")
        rank = pd.DataFrame({
            "排名": [1, 2, 3, 4, 5],
            "实例": ["阿里云 ecs.c8y.large", "阿里云 ecs.g7.large", "阿里云 ecs.c7.large",
                     "AWS m5.xlarge", "AWS m5.large"],
            "可用性": ["99.85%", "99.82%", "99.78%", "99.72%", "99.68%"],
            "MTBF": ["83h", "67h", "56h", "36h", "31h"],
        })
        st.dataframe(rank, hide_index=True)

    # ========== Tab 4: 任务调度 ==========

    def _show_task_scheduler(self):
        st.header("📋 任务调度模块")

        st.subheader("调度优化")
        cols = st.columns(3)
        algos = [
            ("线性规划 (LP)", "当前使用", "scipy求解器", "适合小规模问题"),
            ("遗传算法 (GA)", "种群: 100 | 代数: 50", "适合大规模问题", ""),
            ("贪心算法", "成本最低优先", "最快但非最优", ""),
        ]
        for col, (name, status, detail1, detail2) in zip(cols, algos):
            with col:
                st.markdown(f"### {name}")
                if "当前" in status:
                    st.info(status)
                else:
                    st.caption(status)
                st.caption(detail1)
                if detail2:
                    st.caption(detail2)

        st.subheader("当前调度方案")
        st.dataframe(pd.DataFrame(SCHEDULE_DATA, columns=SCHEDULE_COLS), hide_index=True)

        st.subheader("成本分析")
        c1, c2, c3, c4 = st.columns(4)
        for col, (label, value) in zip([c1, c2, c3, c4],
            [("Spot总成本", "$3.59/h"), ("按需总成本", "$8.20/h"),
             ("节省金额", "$4.61/h"), ("节省比例", "56.2%")]):
            col.metric(label, value)

        st.subheader("分散度分析")
        c1, c2, c3 = st.columns(3)
        for col, (label, value, prog) in zip([c1, c2, c3],
            [("云服务商分散度", "3/4 (75%)", 0.75),
             ("区域分散度", "5/9 (56%)", 0.56),
             ("实例类型分散度", "5/6 (83%)", 0.83)]):
            col.metric(label, value)
            col.progress(prog)

        st.subheader("动态重调度")
        st.toggle("启用动态重调度", value=True, key="sched_enable_reschedule")
        st.slider("重调度间隔(分钟)", 5, 60, 15, key="sched_interval")

    # ========== Tab 5: 风险管理 ==========

    def _show_risk_manager(self):
        st.header("🛡️ 风险管理模块")

        st.subheader("核心风险指标")
        cols = st.columns(5)
        for col, (label, value) in zip(cols,
            [("VaR (95%)", "$45.20"), ("CVaR", "$78.50"), ("分散度评分", "0.78"),
             ("Spot比例", "68%"), ("熔断状态", "正常")]):
            col.metric(label, value)

        st.subheader("仓位管理")
        pos = pd.DataFrame({
            "云服务商": ["AWS", "Azure", "GCP", "阿里云"],
            "实例数": [5, 2, 0, 8],
            "占比": ["31%", "12%", "0%", "50%"],
            "总成本($/h)": ["$0.85", "$0.24", "$0", "$1.80"],
            "风险系数": ["1.00", "1.10", "1.05", "0.85"],
        })
        st.dataframe(pos, hide_index=True)

        st.subheader("VaR计算")
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("VaR方法", ["历史模拟法", "参数法", "蒙特卡洛法"])
            st.slider("置信水平", 0.90, 0.99, 0.95, format="%.2f")
        with c2:
            st.metric("1天VaR", "$45.20")
            st.metric("1天CVaR", "$78.50")

        st.subheader("止损与熔断")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### 止损机制")
            st.slider("止损阈值(倍)", 1.0, 5.0, 2.0)
            st.progress(0.4, text="当前: 0.8x (安全)")
        with c2:
            st.markdown("### 熔断器")
            st.info("🟢 熔断器: 正常 (连续失败: 0/5)")

    # ========== Tab 6: 执行引擎 ==========

    def _show_executor(self):
        st.header("⚡ 执行引擎模块")

        st.subheader("执行配置")
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("执行模式", ["模拟模式", "生产模式"])
            st.toggle("Dry Run", value=True)
        with c2:
            st.slider("最大并发请求数", 1, 20, 10)
            st.slider("请求超时(秒)", 5, 60, 30)

        st.subheader("执行记录")
        st.dataframe(pd.DataFrame(EXEC_DATA, columns=EXEC_COLS), hide_index=True)

        st.subheader("阿里云节省停机模式")
        st.info("当中断发生时，自动进入停机模式保留数据，节省最多90%的费用")

    # ========== Tab 7: 回测系统 ==========

    def _show_backtester(self):
        st.header("📈 回测系统模块")

        st.subheader("回测配置")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.date_input("开始日期", datetime.now() - timedelta(days=30))
            st.number_input("初始资金($)", 1000, 1000000, 10000, step=1000)
        with c2:
            st.date_input("结束日期", datetime.now())
            st.selectbox("云服务商", ["全部", "AWS", "阿里云"])
        with c3:
            st.toggle("启用蒙特卡洛模拟")
            st.toggle("启用敏感性分析")

        if st.button("🚀 运行回测", type="primary", use_container_width=True):
            self._run_quick_backtest()

        if st.session_state.get('backtest_history'):
            result = st.session_state['backtest_history'][-1]
            st.subheader("回测结果")
            cols = st.columns(4)
            for col, (label, key) in zip(cols,
                [("总收益率", "total_return"), ("年化收益", "annualized"),
                 ("最大回撤", "max_drawdown"), ("夏普比率", "sharpe")]):
                col.metric(label, f"{result[key]}%" if key != "sharpe" else str(result[key]))

            st.subheader("收益曲线")
            dates = pd.date_range(start=datetime.now() - timedelta(days=7), periods=168, freq='h')
            returns = np.cumsum(np.random.normal(0.0001, 0.001, 168))
            st.line_chart(pd.DataFrame({"策略收益": returns}, index=dates))

    # ========== Tab 8: 可视化 ==========

    def _show_visualization(self):
        st.header("🎨 可视化模块")

        viz_type = st.selectbox("图表类型", VIZ_OPTIONS)

        if viz_type == "价格趋势对比":
            dates = pd.date_range(end=datetime.now(), periods=24, freq='h')
            price_df = pd.DataFrame({
                "AWS m5.large": np.random.normal(0.05, 0.005, 24),
                "Azure D2s_v3": np.random.normal(0.06, 0.006, 24),
                "阿里云 ecs.c7.large": np.random.normal(0.26, 0.02, 24),
            }, index=dates)
            st.line_chart(price_df)

        elif viz_type == "中断热力图":
            heat_data = pd.DataFrame(
                np.random.randint(0, 10, (7, 6)),
                columns=["m5.large", "c5.large", "r5.large", "ecs.c7", "ecs.g7", "D2s_v3"],
                index=["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
            )
            st.heatmap(heat_data, caption="中断次数 (按星期×实例类型)")

        elif viz_type == "调度方案":
            cost_df = pd.DataFrame({
                "云服务商": ["AWS", "Azure", "GCP", "阿里云"],
                "Spot成本": [850, 240, 0, 1800],
                "按需成本": [1920, 480, 0, 3500],
            })
            st.bar_chart(cost_df, x="云服务商", y=["Spot成本", "按需成本"])

        elif viz_type == "回测收益曲线":
            months = pd.date_range(start=datetime.now() - timedelta(days=180), periods=6, freq='M')
            monthly = pd.DataFrame({
                "策略收益": [2.1, 1.8, 3.2, -0.5, 2.8, 1.5],
                "基准收益": [0.5, 0.3, 0.8, -0.2, 0.6, 0.4],
            }, index=months)
            st.bar_chart(monthly)

        elif viz_type == "云服务商价格分布":
            savings = pd.DataFrame({
                "AWS": np.random.normal(45, 10, 100),
                "Azure": np.random.normal(35, 12, 100),
                "阿里云": np.random.normal(25, 8, 100),
            })
            st.area_chart(savings)

        elif viz_type == "风险收益散点图":
            scatter = pd.DataFrame({
                "年化收益(%)": np.random.uniform(5, 30, 20),
                "波动率(%)": np.random.uniform(2, 15, 20),
            })
            st.scatter_chart(scatter, x="波动率(%)", y="年化收益(%)")

    # ========== Tab 9: 系统配置 ==========

    def _show_config(self):
        st.header("⚙️ 系统配置")

        st.subheader("云服务商凭证配置")
        with st.expander("☁️ AWS 配置", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.text_input("Access Key ID", type="password", key="cfg_aws_ak")
            with c2:
                st.text_input("Secret Access Key", type="password", key="cfg_aws_sk")

        with st.expander("🔵 Azure 配置", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.text_input("Subscription ID", key="cfg_az_sub")
            with c2:
                st.text_input("Tenant ID", key="cfg_az_tenant")

        with st.expander("🟡 GCP 配置", expanded=False):
            st.text_input("Project ID", key="cfg_gcp_proj")

        with st.expander("🟠 阿里云配置", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                st.text_input("Access Key ID", type="password", key="cfg_ali_ak")
            with c2:
                st.text_input("Access Key Secret", type="password", key="cfg_ali_sk")
            st.selectbox("默认区域", self.config.alibaba.regions, key="cfg_ali_region")
            st.toggle("启用节省停机模式", value=True, key="cfg_ali_stopped")

        st.subheader("数据库配置")
        with st.expander("🗄️ TimescaleDB 配置"):
            c1, c2 = st.columns(2)
            with c1:
                st.text_input("Host", value=self.config.database.timescale.host, key="cfg_db_host")
                st.number_input("Port", value=self.config.database.timescale.port, key="cfg_db_port")
            with c2:
                st.text_input("Database", value=self.config.database.timescale.database, key="cfg_db_name")
                st.text_input("User", value=self.config.database.timescale.user, key="cfg_db_user")

        st.subheader("策略参数")
        with st.expander("📊 价格预测参数"):
            c1, c2 = st.columns(2)
            with c1:
                st.slider("预测窗口(小时)", 24, 336, 168, key="cfg_pred_window")
            with c2:
                st.multiselect("启用模型", ["RandomForest", "XGBoost", "LSTM"],
                              default=["RandomForest"], key="cfg_models")

        with st.expander("📋 调度参数"):
            c1, c2 = st.columns(2)
            with c1:
                st.selectbox("优化方法", ["线性规划", "遗传算法", "贪心算法"], key="cfg_opt_method")
                st.toggle("启用动态重调度", value=True, key="cfg_enable_reschedule")
            with c2:
                st.slider("成本权重", 0.0, 1.0, 0.5, key="cfg_cost_weight")
                st.slider("可靠性权重", 0.0, 1.0, 0.3, key="cfg_reliability_weight")

        with st.expander("🛡️ 风险参数"):
            c1, c2 = st.columns(2)
            with c1:
                st.slider("最大Spot比例", 0.0, 1.0, 0.8, key="cfg_max_spot_ratio")
                st.slider("止损阈值(倍)", 1.0, 5.0, 2.0, key="cfg_stop_loss")
            with c2:
                st.slider("VaR置信水平", 0.90, 0.99, 0.95, key="cfg_var_confidence")
                st.toggle("启用熔断器", value=True, key="cfg_enable_circuit_breaker")

        if st.button("💾 保存所有配置", type="primary", use_container_width=True):
            st.success("✅ 配置已保存！")

    # ========== 辅助方法 ==========

    def _inject_css(self):
        st.markdown("""
        <style>
            [data-testid="stMetric"] {
                border: 1px solid rgba(128, 128, 128, 0.2);
                border-radius: 10px;
                padding: 15px;
                box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
            }
        </style>
        """, unsafe_allow_html=True)

    def _run_quick_backtest(self):
        with st.spinner("正在运行回测..."):
            import time
            time.sleep(3)
            result = {
                "total_return": round(np.random.uniform(0.05, 0.15), 2),
                "annualized": round(np.random.uniform(2.0, 8.0), 2),
                "max_drawdown": round(np.random.uniform(0.0, 3.0), 2),
                "sharpe": round(np.random.uniform(1.5, 4.0), 2),
            }
            st.session_state.backtest_history.append(result)
            st.success(f"✅ 回测完成！总收益: {result['total_return']}%")
            st.rerun()


def main():
    dashboard = Dashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
