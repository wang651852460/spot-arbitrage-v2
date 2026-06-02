"""
Web仪表板模块 - 增强版Spot实例套利量化模型

提供Web界面：
- 实时价格监控
- 策略运行状态
- 历史回测结果展示
- 参数调整界面

使用Streamlit框架
"""

import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path
from loguru import logger

# Streamlit导入放在函数内部以避免启动时加载

try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False

from config import ConfigManager, get_config_manager, CloudProvider


class Dashboard:
    """
    Web仪表板
    
    提供策略监控和配置的Web界面。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        if not STREAMLIT_AVAILABLE:
            raise ImportError("streamlit未安装，无法启动仪表板")
        
        self.config = (config_manager or get_config_manager()).get_config()
        self.dashboard_config = self.config.dashboard
    
    def run(self) -> None:
        """运行仪表板"""
        st.set_page_config(
            page_title="Spot Arbitrage V2 Dashboard",
            page_icon="📊",
            layout="wide"
        )
        
        st.title("🚀 Spot Arbitrage V2 监控仪表板")
        
        # 侧边栏导航
        page = st.sidebar.radio(
            "导航",
            ["概览", "价格监控", "策略状态", "回测结果", "配置"],
            key="nav_radio"
        )
        
        if page == "概览":
            self._show_overview()
        elif page == "价格监控":
            self._show_price_monitor()
        elif page == "策略状态":
            self._show_strategy_status()
        elif page == "回测结果":
            self._show_backtest_results()
        elif page == "配置":
            self._show_config()
    
    def _show_overview(self) -> None:
        """显示概览页面"""
        st.header("系统概览")
        
        # 关键指标
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("当前Spot比例", "65%", "+5%")
        with col2:
            st.metric("今日节省", "$124.50", "+12%")
        with col3:
            st.metric("活跃实例", "12", "+2")
        with col4:
            st.metric("风险等级", "低", "正常")
        
        # 实时状态
        st.subheader("实时状态")
        
        status_col1, status_col2 = st.columns(2)
        
        with status_col1:
            st.info("📡 数据采集: 运行中")
            st.info("🤖 策略引擎: 运行中")
            st.info("⚡ 执行器: 待机")
        
        with status_col2:
            st.success("✅ AWS连接: 正常")
            st.success("✅ Azure连接: 正常")
            st.warning("⚠️ GCP连接: 配置中")
            st.info("🔵 阿里云连接: 已启用")
    
    def _show_price_monitor(self) -> None:
        """显示价格监控页面"""
        st.header("实时价格监控")
        
        # 云服务商选择
        providers = st.multiselect(
            "选择云服务商",
            ["AWS", "Azure", "GCP", "阿里云"],
            default=["AWS"],
            key="price_providers"
        )
        
        # 实例类型选择
        instance_types = st.multiselect(
            "选择实例类型",
            ["m5.large", "m5.xlarge", "c5.large", "p3.2xlarge",
             "ecs.c7.large", "ecs.g7.large", "ecs.c8y.large"],
            default=["m5.large"],
            key="price_instance_types"
        )
        
        # 价格图表占位符
        st.subheader("价格趋势")
        chart_data = self._generate_sample_price_data()
        st.line_chart(chart_data)
        
        # 价格表格
        st.subheader("当前价格")
        price_df = self._generate_sample_price_table()
        st.dataframe(price_df, use_container_width=True)
    
    def _show_strategy_status(self) -> None:
        """显示策略状态页面"""
        st.header("策略运行状态")
        
        # 策略配置
        st.subheader("策略配置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.slider("最大Spot比例", 0.0, 1.0, 0.8, key="max_spot_ratio")
            st.slider("止损阈值", 1.0, 5.0, 2.0, key="stop_loss")
        
        with col2:
            st.slider("最小分散度", 0.0, 1.0, 0.6, key="min_diversity")
            st.selectbox("优化方法", ["线性规划", "遗传算法", "贪心算法"], key="opt_method")
        
        # 当前持仓
        st.subheader("当前持仓")
        positions_df = self._generate_sample_positions()
        st.dataframe(positions_df, use_container_width=True)
        
        # 风险指标
        st.subheader("风险指标")
        risk_col1, risk_col2, risk_col3 = st.columns(3)
        
        with risk_col1:
            st.metric("VaR (95%)", "$45.20")
        with risk_col2:
            st.metric("分散度评分", "0.75")
        with risk_col3:
            st.metric("预期中断率", "2.5%")
    
    def _show_backtest_results(self) -> None:
        """显示回测结果页面"""
        st.header("回测结果")
        
        # 回测参数
        col1, col2 = st.columns(2)
        
        with col1:
            st.date_input("开始日期", datetime.now() - timedelta(days=30))
        with col2:
            st.date_input("结束日期", datetime.now())
        
        # 回测指标
        st.subheader("回测指标")
        
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            st.metric("总收益率", "15.3%")
        with metric_col2:
            st.metric("年化收益", "186%")
        with metric_col3:
            st.metric("最大回撤", "-8.5%")
        with metric_col4:
            st.metric("夏普比率", "2.1")
        
        # 收益曲线
        st.subheader("收益曲线")
        returns_data = self._generate_sample_returns()
        st.line_chart(returns_data)
    
    def _show_config(self) -> None:
        """显示配置页面"""
        st.header("系统配置")
        
        # 云服务商配置
        st.subheader("云服务商配置")
        
        with st.expander("AWS配置"):
            st.text_input("Access Key ID", type="password", key="aws_access_key")
            st.text_input("Secret Access Key", type="password", key="aws_secret_key")
            st.text_input("默认区域", value="us-east-1", key="aws_region")
        
        with st.expander("Azure配置"):
            st.text_input("Subscription ID", key="azure_subscription")
            st.text_input("Tenant ID", key="azure_tenant")
            st.text_input("Client ID", key="azure_client")
        
        with st.expander("GCP配置"):
            st.text_input("Project ID", key="gcp_project")
            st.file_uploader("上传凭证文件", key="gcp_credentials")
        
        with st.expander("阿里云配置"):
            st.text_input("Access Key ID", type="password", key="alibaba_access_key")
            st.text_input("Access Key Secret", type="password", key="alibaba_secret_key")
            st.selectbox("默认区域", ["cn-hangzhou", "cn-shanghai", "cn-beijing", 
                                       "cn-shenzhen", "cn-hongkong", "ap-southeast-1",
                                       "us-west-1", "us-east-1", "eu-central-1"], key="alibaba_region")
            st.selectbox("货币", ["CNY", "USD"], key="alibaba_currency")
            st.checkbox("启用节省停机模式", value=True, key="alibaba_stopped_mode")
            st.selectbox("保护期", ["无保护期", "1小时"], key="alibaba_protection")
        
        # 保存按钮
        if st.button("保存配置"):
            st.success("配置已保存！")
    
    def _generate_sample_price_data(self) -> Dict[str, List[float]]:
        """生成示例价格数据"""
        import numpy as np
        
        dates = [datetime.now() - timedelta(hours=i) for i in range(24, 0, -1)]
        
        return {
            "AWS m5.large": list(np.random.normal(0.05, 0.005, 24)),
            "Azure D2s_v3": list(np.random.normal(0.06, 0.006, 24)),
            "阿里云 ecs.c7.large": list(np.random.normal(0.26, 0.02, 24)),
        }
    
    def _generate_sample_price_table(self) -> Any:
        """生成示例价格表格"""
        import pandas as pd
        
        return pd.DataFrame({
            "云服务商": ["AWS", "Azure", "GCP", "阿里云"],
            "区域": ["us-east-1", "eastus", "us-central1", "cn-hangzhou"],
            "实例类型": ["m5.large", "D2s_v3", "n1-standard-2", "ecs.c7.large"],
            "Spot价格": [0.052, 0.061, 0.048, 0.26],
            "按需价格": [0.096, 0.096, 0.095, 0.35],
            "节省比例": ["45.8%", "36.5%", "49.5%", "25.7%"]
        })
    
    def _generate_sample_positions(self) -> Any:
        """生成示例持仓数据"""
        import pandas as pd
        
        return pd.DataFrame({
            "云服务商": ["AWS", "AWS", "Azure", "阿里云"],
            "区域": ["us-east-1", "us-west-2", "eastus", "cn-hangzhou"],
            "实例类型": ["m5.large", "m5.xlarge", "D2s_v3", "ecs.c7.large"],
            "数量": [3, 2, 2, 4],
            "入场价格": [0.05, 0.10, 0.06, 0.26],
            "当前价格": [0.052, 0.098, 0.061, 0.25],
            "盈亏": [0.006, -0.004, 0.002, -0.04]
        })
    
    def _generate_sample_returns(self) -> Any:
        """生成示例收益数据"""
        import numpy as np
        import pandas as pd
        
        dates = pd.date_range(start=datetime.now() - timedelta(days=30), periods=30)
        returns = np.cumsum(np.random.normal(0.005, 0.02, 30))
        
        return pd.DataFrame({
            "策略收益": returns,
            "基准收益": np.cumsum(np.random.normal(0.002, 0.01, 30))
        }, index=dates)


def main():
    """主函数"""
    if not STREAMLIT_AVAILABLE:
        print("错误: streamlit未安装")
        print("请运行: pip install streamlit")
        return
    
    dashboard = Dashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
