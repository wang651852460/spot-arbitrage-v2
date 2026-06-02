"""
可视化模块 - 增强版Spot实例套利量化模型

提供可视化功能：
- 价格趋势图
- 中断热力图
- 调度方案可视化
- 回测结果对比图
- 支持matplotlib和plotly
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from loguru import logger

# 尝试导入可视化库
try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Rectangle
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logger.warning("matplotlib未安装，matplotlib可视化功能不可用")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning("plotly未安装，plotly可视化功能不可用")

from config import ConfigManager, get_config_manager, CloudProvider


class Visualizer:
    """
    可视化器
    
    提供多种可视化功能。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = (config_manager or get_config_manager()).get_config().visualization
        self.backend = self.config.backend
        self.default_figsize = self.config.default_figsize
        self.color_palette = self.config.color_palette
        self.save_format = self.config.save_format
        self.dpi = self.config.dpi
    
    def plot_price_trends(self, df: pd.DataFrame, 
                         save_path: Optional[str] = None,
                         interactive: Optional[bool] = None) -> Any:
        """
        绘制价格趋势图
        
        Args:
            df: 价格数据DataFrame
            save_path: 保存路径
            interactive: 是否交互式
            
        Returns:
            图表对象
        """
        interactive = interactive if interactive is not None else self.config.interactive
        
        if interactive and PLOTLY_AVAILABLE:
            return self._plot_price_trends_plotly(df, save_path)
        elif MATPLOTLIB_AVAILABLE:
            return self._plot_price_trends_matplotlib(df, save_path)
        else:
            logger.warning("没有可用的可视化库")
            return None
    
    def _plot_price_trends_matplotlib(self, df: pd.DataFrame, 
                                      save_path: Optional[str] = None) -> plt.Figure:
        """使用matplotlib绘制价格趋势"""
        fig, axes = plt.subplots(2, 1, figsize=self.default_figsize, dpi=self.dpi)
        
        # 按实例类型分组
        for instance_type in df['instance_type'].unique():
            data = df[df['instance_type'] == instance_type]
            axes[0].plot(data['timestamp'], data['spot_price'], 
                        label=instance_type, alpha=0.7)
        
        axes[0].set_title('Spot Price Trends')
        axes[0].set_xlabel('Time')
        axes[0].set_ylabel('Price ($)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 节省百分比
        if 'savings_percent' in df.columns:
            axes[1].plot(df['timestamp'], df['savings_percent'], 
                        color='green', alpha=0.7)
            axes[1].set_title('Savings Percentage')
            axes[1].set_xlabel('Time')
            axes[1].set_ylabel('Savings (%)')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, format=self.save_format, dpi=self.dpi)
            logger.info(f"图表已保存到: {save_path}")
        
        return fig
    
    def _plot_price_trends_plotly(self, df: pd.DataFrame,
                                  save_path: Optional[str] = None) -> go.Figure:
        """使用plotly绘制价格趋势"""
        fig = make_subplots(rows=2, cols=1, 
                           subplot_titles=('Spot Price Trends', 'Savings Percentage'))
        
        # 按实例类型分组
        for instance_type in df['instance_type'].unique():
            data = df[df['instance_type'] == instance_type]
            fig.add_trace(
                go.Scatter(x=data['timestamp'], y=data['spot_price'],
                          mode='lines', name=instance_type),
                row=1, col=1
            )
        
        if 'savings_percent' in df.columns:
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['savings_percent'],
                          mode='lines', name='Savings %', line=dict(color='green')),
                row=2, col=1
            )
        
        fig.update_layout(height=600, showlegend=True)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(save_path.replace('.png', '.html'))
        
        return fig
    
    def plot_interruption_heatmap(self, interruption_data: pd.DataFrame,
                                  save_path: Optional[str] = None) -> Any:
        """
        绘制中断热力图
        
        Args:
            interruption_data: 中断数据
            save_path: 保存路径
            
        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib未安装")
            return None
        
        # 创建透视表
        pivot = interruption_data.pivot_table(
            values='interruption_count' if 'interruption_count' in interruption_data.columns else 'duration_minutes',
            index='hour' if 'hour' in interruption_data.columns else 'region',
            columns='day_of_week' if 'day_of_week' in interruption_data.columns else 'instance_type',
            aggfunc='mean'
        )
        
        fig, ax = plt.subplots(figsize=self.default_figsize, dpi=self.dpi)
        
        import seaborn as sns
        sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax)
        
        ax.set_title('Interruption Heatmap')
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, format=self.save_format, dpi=self.dpi)
        
        return fig
    
    def plot_schedule_allocation(self, allocations: List[Any],
                                 save_path: Optional[str] = None) -> Any:
        """
        绘制调度方案可视化
        
        Args:
            allocations: 分配列表
            save_path: 保存路径
            
        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib未安装")
            return None
        
        # 准备数据
        providers = [a.provider.value for a in allocations]
        costs = [a.estimated_cost for a in allocations]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=self.dpi)
        
        # 饼图：按云服务商分布
        provider_costs = {}
        for p, c in zip(providers, costs):
            provider_costs[p] = provider_costs.get(p, 0) + c
        
        ax1.pie(provider_costs.values(), labels=provider_costs.keys(), autopct='%1.1f%%')
        ax1.set_title('Cost Distribution by Provider')
        
        # 柱状图：各分配成本
        ax2.bar(range(len(allocations)), costs)
        ax2.set_title('Cost by Allocation')
        ax2.set_xlabel('Allocation Index')
        ax2.set_ylabel('Cost ($)')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, format=self.save_format, dpi=self.dpi)
        
        return fig
    
    def plot_backtest_comparison(self, results: Dict[str, pd.DataFrame],
                                 save_path: Optional[str] = None) -> Any:
        """
        绘制回测结果对比图
        
        Args:
            results: 回测结果字典 {strategy_name: results_df}
            save_path: 保存路径
            
        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib未安装")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        
        # 收益曲线
        for name, df in results.items():
            if 'cumulative_return' in df.columns:
                axes[0, 0].plot(df.index, df['cumulative_return'], label=name)
        axes[0, 0].set_title('Cumulative Returns')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Return')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 回撤
        for name, df in results.items():
            if 'drawdown' in df.columns:
                axes[0, 1].fill_between(df.index, df['drawdown'], 0, 
                                       label=name, alpha=0.3)
        axes[0, 1].set_title('Drawdown')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Drawdown')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 月度收益热力图
        # 简化处理
        axes[1, 0].text(0.5, 0.5, 'Monthly Returns Heatmap\n(Placeholder)',
                       ha='center', va='center')
        axes[1, 0].set_title('Monthly Returns')
        
        # 风险收益散点图
        for name, df in results.items():
            if 'return' in df.columns and 'volatility' in df.columns:
                axes[1, 1].scatter(df['volatility'].mean(), df['return'].mean(), 
                                  label=name, s=100)
        axes[1, 1].set_title('Risk-Return Profile')
        axes[1, 1].set_xlabel('Volatility')
        axes[1, 1].set_ylabel('Return')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, format=self.save_format, dpi=self.dpi)
        
        return fig
    
    def create_dashboard_figure(self, data: Dict[str, Any]) -> Any:
        """
        创建仪表板图表
        
        Args:
            data: 数据字典
            
        Returns:
            图表对象
        """
        if not PLOTLY_AVAILABLE:
            logger.warning("plotly未安装")
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Price Trends', 'Risk Metrics', 
                           'Allocation', 'Performance'),
            specs=[[{"secondary_y": True}, {"type": "indicator"}],
                   [{"type": "domain"}, {"type": "scatter"}]]
        )
        
        # 这里可以添加更多的仪表板组件
        
        fig.update_layout(height=800, showlegend=False)
        return fig
    
    def plot_provider_comparison(self, df: pd.DataFrame,
                                save_path: Optional[str] = None) -> Any:
        """
        绘制云服务商价格对比图
        
        Args:
            df: 价格数据DataFrame（需包含provider, spot_price, savings_percent列）
            save_path: 保存路径
            
        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("matplotlib未安装")
            return None
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=self.dpi)
        
        # 云服务商颜色映射
        provider_colors = {
            'aws': '#FF9900',
            'azure': '#0078D4',
            'gcp': '#4285F4',
            'alibaba': '#FF6A00',
        }
        
        # 按云服务商分组绘制价格分布
        for provider in df['provider'].unique():
            provider_data = df[df['provider'] == provider]
            color = provider_colors.get(provider, '#333333')
            label = provider.upper()
            
            # 价格箱线图
            prices = provider_data['spot_price'].dropna()
            if len(prices) > 0:
                axes[0].boxplot(prices.values, positions=[list(df['provider'].unique()).index(provider)],
                               labels=[label], patch_artist=True,
                               boxprops=dict(facecolor=color, alpha=0.7))
        
        axes[0].set_title('Spot Price Distribution by Provider')
        axes[0].set_ylabel('Price')
        axes[0].grid(True, alpha=0.3)
        
        # 节省百分比对比
        if 'savings_percent' in df.columns:
            for provider in df['provider'].unique():
                provider_data = df[df['provider'] == provider]
                color = provider_colors.get(provider, '#333333')
                axes[1].hist(provider_data['savings_percent'].dropna(), 
                           alpha=0.5, label=provider.upper(), color=color, bins=20)
        
        axes[1].set_title('Savings Distribution by Provider')
        axes[1].set_xlabel('Savings (%)')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, format=self.save_format, dpi=self.dpi)
            logger.info(f"云服务商对比图已保存到: {save_path}")
        
        return fig


if __name__ == "__main__":
    # 测试可视化模块
    from datetime import datetime, timedelta
    
    visualizer = Visualizer()
    
    # 创建测试数据
    dates = pd.date_range(start=datetime.now() - timedelta(days=7), 
                         periods=168, freq='H')
    
    df = pd.DataFrame({
        'timestamp': dates,
        'instance_type': ['m5.large'] * 168,
        'spot_price': np.random.normal(0.05, 0.01, 168),
        'on_demand_price': [0.096] * 168,
        'savings_percent': np.random.normal(45, 5, 168)
    })
    
    print("\n=== 测试价格趋势图 ===")
    if MATPLOTLIB_AVAILABLE:
        fig = visualizer.plot_price_trends(df, save_path="results/price_trends.png")
        print("价格趋势图已生成")
    else:
        print("matplotlib未安装，跳过")
