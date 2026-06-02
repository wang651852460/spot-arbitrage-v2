"""
风险管理模块 - 增强版Spot实例套利量化模型

提供全面的风险管理功能：
- 仓位控制（最大Spot比例限制）
- 止损机制
- 分散度管理
- VaR计算（风险价值）
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from collections import defaultdict
from loguru import logger

from config import ConfigManager, get_config_manager, CloudProvider
from data_collector import SpotPriceData


class RiskLevel(Enum):
    """风险等级"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Position:
    """仓位信息"""
    provider: CloudProvider
    region: str
    instance_type: str
    count: int
    entry_price: float
    current_price: float
    entry_time: datetime
    unrealized_pnl: float = 0.0


@dataclass
class RiskMetrics:
    """风险指标"""
    total_exposure: float
    spot_ratio: float
    var_95: float
    var_99: float
    max_drawdown: float
    sharpe_ratio: float
    diversification_score: float
    risk_level: RiskLevel


@dataclass
class StopLossTrigger:
    """止损触发信息"""
    triggered: bool
    position: Optional[Position] = None
    loss_amount: float = 0.0
    loss_percent: float = 0.0
    reason: str = ""


class PositionManager:
    """
    仓位管理器
    
    管理Spot实例仓位，控制Spot比例。
    """
    
    def __init__(self, max_spot_ratio: float = 0.8):
        self.max_spot_ratio = max_spot_ratio
        self.positions: Dict[str, Position] = {}
        self.total_capital: float = 0.0
        self.spot_exposure: float = 0.0
    
    def set_capital(self, capital: float) -> None:
        """设置总资金"""
        self.total_capital = capital
    
    def add_position(self, position: Position) -> bool:
        """
        添加仓位
        
        Returns:
            是否成功添加
        """
        position_value = position.count * position.entry_price
        
        # 检查Spot比例限制
        new_spot_exposure = self.spot_exposure + position_value
        new_spot_ratio = new_spot_exposure / self.total_capital if self.total_capital > 0 else 1.0
        
        if new_spot_ratio > self.max_spot_ratio:
            logger.warning(f"添加仓位将超出Spot比例限制: {new_spot_ratio:.2%} > {self.max_spot_ratio:.2%}")
            return False
        
        key = f"{position.provider.value}:{position.region}:{position.instance_type}"
        self.positions[key] = position
        self.spot_exposure = new_spot_exposure
        
        logger.info(f"添加仓位: {key}, 数量: {position.count}, 价格: ${position.entry_price:.4f}")
        return True
    
    def remove_position(self, provider: CloudProvider, region: str, 
                       instance_type: str) -> Optional[Position]:
        """移除仓位"""
        key = f"{provider.value}:{region}:{instance_type}"
        if key in self.positions:
            position = self.positions.pop(key)
            self.spot_exposure -= position.count * position.entry_price
            logger.info(f"移除仓位: {key}")
            return position
        return None
    
    def update_prices(self, price_data: Dict[str, float]) -> None:
        """更新价格并计算未实现盈亏"""
        for key, position in self.positions.items():
            if key in price_data:
                position.current_price = price_data[key]
                position.unrealized_pnl = (
                    position.current_price - position.entry_price
                ) * position.count
    
    def get_spot_ratio(self) -> float:
        """获取当前Spot比例"""
        if self.total_capital <= 0:
            return 0.0
        return self.spot_exposure / self.total_capital
    
    def get_total_pnl(self) -> float:
        """获取总盈亏"""
        return sum(p.unrealized_pnl for p in self.positions.values())
    
    def get_positions_by_provider(self) -> Dict[CloudProvider, List[Position]]:
        """按云服务商分组获取仓位"""
        by_provider = defaultdict(list)
        for pos in self.positions.values():
            by_provider[pos.provider].append(pos)
        return dict(by_provider)


class StopLossManager:
    """
    止损管理器
    
    管理止损触发和切换逻辑。
    """
    
    def __init__(self, stop_loss_threshold: float = 2.0):
        self.stop_loss_threshold = stop_loss_threshold
        self.triggered_stops: List[StopLossTrigger] = []
    
    def check_stop_loss(self, position: Position, 
                       current_cost: float,
                       on_demand_cost: float) -> StopLossTrigger:
        """
        检查是否需要止损
        
        Args:
            position: 仓位信息
            current_cost: 当前Spot成本
            on_demand_cost: 按需实例成本
            
        Returns:
            止损触发信息
        """
        # 计算成本倍数
        if current_cost > 0:
            cost_multiplier = on_demand_cost / current_cost
        else:
            cost_multiplier = float('inf')
        
        # 检查是否触发止损
        if cost_multiplier > self.stop_loss_threshold:
            loss_amount = current_cost - on_demand_cost
            loss_percent = (current_cost - on_demand_cost) / on_demand_cost * 100
            
            trigger = StopLossTrigger(
                triggered=True,
                position=position,
                loss_amount=loss_amount,
                loss_percent=loss_percent,
                reason=f"成本超过按需价格{self.stop_loss_threshold}倍"
            )
            
            self.triggered_stops.append(trigger)
            logger.warning(f"止损触发: {position.provider.value}/{position.region}/"
                          f"{position.instance_type}, 损失: ${loss_amount:.2f}")
            
            return trigger
        
        return StopLossTrigger(triggered=False)
    
    def check_all_positions(self, positions: List[Position],
                           price_data: Dict[str, float],
                           on_demand_prices: Dict[str, float]) -> List[StopLossTrigger]:
        """检查所有仓位的止损"""
        triggers = []
        
        for position in positions:
            key = f"{position.provider.value}:{position.region}:{position.instance_type}"
            current_cost = price_data.get(key, position.entry_price)
            on_demand_cost = on_demand_prices.get(key, position.entry_price * 2)
            
            trigger = self.check_stop_loss(position, current_cost, on_demand_cost)
            if trigger.triggered:
                triggers.append(trigger)
        
        return triggers
    
    def get_triggered_stops(self) -> List[StopLossTrigger]:
        """获取已触发的止损列表"""
        return self.triggered_stops.copy()
    
    def clear_triggered_stops(self) -> None:
        """清空已触发的止损记录"""
        self.triggered_stops = []


class DiversificationAnalyzer:
    """
    分散度分析器
    
    分析仓位在AZ、区域、云服务商之间的分散程度。
    """
    
    def __init__(self, min_az_count: int = 2, min_region_count: int = 1, 
                 min_cloud_count: int = 1):
        self.min_az_count = min_az_count
        self.min_region_count = min_region_count
        self.min_cloud_count = min_cloud_count
    
    def analyze(self, positions: List[Position]) -> Dict[str, Any]:
        """
        分析分散度
        
        Args:
            positions: 仓位列表
            
        Returns:
            分散度分析结果
        """
        if not positions:
            return {
                "score": 0.0,
                "cloud_providers": 0,
                "regions": 0,
                "availability_zones": 0,
                "is_diversified": False
            }
        
        # 统计
        providers = set(p.provider for p in positions)
        regions = set(p.region for p in positions)
        # 简化处理，假设每个region有3个AZ
        azs = len(regions) * 3
        
        # 计算分散度评分
        provider_score = min(1.0, len(providers) / self.min_cloud_count)
        region_score = min(1.0, len(regions) / self.min_region_count)
        az_score = min(1.0, azs / self.min_az_count)
        
        overall_score = (provider_score * 0.4 + region_score * 0.3 + az_score * 0.3)
        
        is_diversified = (
            len(providers) >= self.min_cloud_count and
            len(regions) >= self.min_region_count and
            azs >= self.min_az_count
        )
        
        return {
            "score": overall_score,
            "cloud_providers": len(providers),
            "regions": len(regions),
            "availability_zones": azs,
            "is_diversified": is_diversified,
            "provider_breakdown": {
                p.value: sum(pos.count for pos in positions if pos.provider == p)
                for p in providers
            },
            "region_breakdown": {
                r: sum(pos.count for pos in positions if pos.region == r)
                for r in regions
            }
        }
    
    def get_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        """根据分析结果生成建议"""
        recommendations = []
        
        if analysis["cloud_providers"] < self.min_cloud_count:
            recommendations.append(
                f"建议增加云服务商分散度，当前{analysis['cloud_providers']}个，"
                f"目标至少{self.min_cloud_count}个"
            )
        
        if analysis["regions"] < self.min_region_count:
            recommendations.append(
                f"建议增加区域分散度，当前{analysis['regions']}个，"
                f"目标至少{self.min_region_count}个"
            )
        
        if analysis["availability_zones"] < self.min_az_count:
            recommendations.append(
                f"建议增加可用区分散度，当前{analysis['availability_zones']}个，"
                f"目标至少{self.min_az_count}个"
            )
        
        if not recommendations:
            recommendations.append("分散度良好，继续保持")
        
        return recommendations


class VaRCalculator:
    """
    风险价值（VaR）计算器
    
    计算投资组合的VaR。
    """
    
    def __init__(self, confidence_level: float = 0.95, 
                 time_horizon: int = 1,
                 method: str = "historical"):
        self.confidence_level = confidence_level
        self.time_horizon = time_horizon
        self.method = method
    
    def calculate_var(self, returns: np.ndarray, portfolio_value: float) -> float:
        """
        计算VaR
        
        Args:
            returns: 收益率数组
            portfolio_value: 投资组合价值
            
        Returns:
            VaR值（正数表示损失）
        """
        if len(returns) == 0:
            return 0.0
        
        if self.method == "historical":
            return self._historical_var(returns, portfolio_value)
        elif self.method == "parametric":
            return self._parametric_var(returns, portfolio_value)
        elif self.method == "monte_carlo":
            return self._monte_carlo_var(returns, portfolio_value)
        else:
            return self._historical_var(returns, portfolio_value)
    
    def _historical_var(self, returns: np.ndarray, portfolio_value: float) -> float:
        """历史模拟法计算VaR"""
        percentile = (1 - self.confidence_level) * 100
        var_percentile = np.percentile(returns, percentile)
        return abs(var_percentile * portfolio_value * np.sqrt(self.time_horizon))
    
    def _parametric_var(self, returns: np.ndarray, portfolio_value: float) -> float:
        """参数法计算VaR（假设正态分布）"""
        mean = np.mean(returns)
        std = np.std(returns)
        
        from scipy.stats import norm
        z_score = norm.ppf(1 - self.confidence_level)
        
        var = (mean - z_score * std) * portfolio_value * np.sqrt(self.time_horizon)
        return abs(var)
    
    def _monte_carlo_var(self, returns: np.ndarray, portfolio_value: float) -> float:
        """蒙特卡洛模拟计算VaR"""
        mean = np.mean(returns)
        std = np.std(returns)
        
        # 模拟收益率
        np.random.seed(42)
        simulated_returns = np.random.normal(mean, std, 10000)
        
        return self._historical_var(simulated_returns, portfolio_value)
    
    def calculate_cvar(self, returns: np.ndarray, portfolio_value: float) -> float:
        """
        计算条件VaR（CVaR/Expected Shortfall）
        
        Args:
            returns: 收益率数组
            portfolio_value: 投资组合价值
            
        Returns:
            CVaR值
        """
        if len(returns) == 0:
            return 0.0
        
        var = self.calculate_var(returns, 1.0)  # 先计算百分比VaR
        
        # CVaR是超过VaR的平均损失
        tail_losses = returns[returns <= -var]
        if len(tail_losses) > 0:
            cvar_percent = abs(np.mean(tail_losses))
        else:
            cvar_percent = var
        
        return cvar_percent * portfolio_value


class CircuitBreaker:
    """
    熔断器
    
    实现熔断机制，防止连续失败。
    """
    
    def __init__(self, threshold: int = 5, timeout: int = 300):
        self.threshold = threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time: Optional[datetime] = None
        self.state = "closed"  # closed, open, half_open
    
    def record_success(self) -> None:
        """记录成功"""
        self.failure_count = 0
        if self.state == "half_open":
            self.state = "closed"
    
    def record_failure(self) -> None:
        """记录失败"""
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        
        if self.failure_count >= self.threshold:
            self.state = "open"
            logger.warning(f"熔断器打开，连续失败{self.failure_count}次")
    
    def can_execute(self) -> bool:
        """检查是否可以执行"""
        if self.state == "closed":
            return True
        
        if self.state == "open":
            # 检查是否超过超时时间
            if self.last_failure_time:
                elapsed = (datetime.now() - self.last_failure_time).total_seconds()
                if elapsed > self.timeout:
                    self.state = "half_open"
                    logger.info("熔断器进入半开状态")
                    return True
            return False
        
        return True  # half_open
    
    def get_state(self) -> str:
        """获取熔断器状态"""
        return self.state


class RiskManager:
    """
    风险管理器
    
    统一管理所有风险相关功能。
    支持阿里云特定的风险参数（保护期降低风险、节省停机模式降低损失）。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = (config_manager or get_config_manager()).get_config().strategy.risk_manager
        
        # 初始化子管理器
        self.position_manager = PositionManager(self.config.max_spot_ratio)
        self.stop_loss_manager = StopLossManager(self.config.stop_loss_threshold)
        self.diversification_analyzer = DiversificationAnalyzer(
            self.config.min_az_count,
            self.config.min_region_count,
            self.config.min_cloud_count
        )
        self.var_calculator = VaRCalculator(
            self.config.var_confidence_level,
            self.config.var_time_horizon,
            self.config.var_method
        )
        
        # 熔断器
        if self.config.circuit_breaker_enabled:
            self.circuit_breaker = CircuitBreaker(
                self.config.circuit_breaker_threshold,
                self.config.circuit_breaker_timeout
            )
        else:
            self.circuit_breaker = None
        
        # 历史收益数据（用于VaR计算）
        self.returns_history: List[float] = []
        
        # 各云服务商风险参数
        self.provider_risk_params = {
            CloudProvider.AWS: {
                'risk_multiplier': 1.0,       # 基准风险乘数
                'interruption_notice': 2,     # 2分钟通知
                'protection_period': 0,       # 无保护期
                'stopped_mode': False,        # 无节省停机模式
                'max_discount': 0.9,          # 最大折扣90%
            },
            CloudProvider.AZURE: {
                'risk_multiplier': 0.95,
                'interruption_notice': 1,
                'protection_period': 0,
                'stopped_mode': False,
                'max_discount': 0.8,
            },
            CloudProvider.GCP: {
                'risk_multiplier': 1.05,
                'interruption_notice': 1,
                'protection_period': 0,
                'stopped_mode': False,
                'max_discount': 0.85,
            },
            CloudProvider.ALIBABA: {
                'risk_multiplier': 0.85,      # 阿里云风险较低（保护期+长通知）
                'interruption_notice': 5,     # 5分钟通知
                'protection_period': 1,       # 1小时保护期
                'stopped_mode': True,          # 支持节省停机模式
                'max_discount': 0.9,          # 折扣10%-100%
            },
        }
    
    def set_capital(self, capital: float) -> None:
        """设置总资金"""
        self.position_manager.set_capital(capital)
    
    def add_position(self, position: Position) -> Tuple[bool, str]:
        """
        添加仓位（带风险控制）
        
        Returns:
            (是否成功, 原因)
        """
        # 检查熔断器
        if self.circuit_breaker and not self.circuit_breaker.can_execute():
            return False, "熔断器打开，暂停交易"
        
        # 检查Spot比例
        current_ratio = self.position_manager.get_spot_ratio()
        if current_ratio >= self.config.max_spot_ratio:
            return False, f"Spot比例已达上限: {current_ratio:.2%}"
        
        # 尝试添加仓位
        if self.position_manager.add_position(position):
            return True, "成功"
        else:
            return False, "超出Spot比例限制"
    
    def check_risk(self, price_data: Dict[str, float],
                  on_demand_prices: Dict[str, float]) -> Dict[str, Any]:
        """
        全面风险检查
        
        Returns:
            风险检查结果
        """
        positions = list(self.position_manager.positions.values())
        
        # 更新价格
        self.position_manager.update_prices(price_data)
        
        # 检查止损
        stop_triggers = self.stop_loss_manager.check_all_positions(
            positions, price_data, on_demand_prices
        )
        
        # 分析分散度
        div_analysis = self.diversification_analyzer.analyze(positions)
        
        # 计算风险指标
        risk_metrics = self._calculate_risk_metrics(positions)
        
        # 确定风险等级
        risk_level = self._determine_risk_level(risk_metrics, div_analysis, stop_triggers)
        
        return {
            "risk_level": risk_level.value,
            "risk_metrics": {
                "total_exposure": risk_metrics.total_exposure,
                "spot_ratio": risk_metrics.spot_ratio,
                "var_95": risk_metrics.var_95,
                "max_drawdown": risk_metrics.max_drawdown,
                "diversification_score": risk_metrics.diversification_score
            },
            "stop_loss_triggers": [
                {
                    "provider": t.position.provider.value if t.position else None,
                    "loss_amount": t.loss_amount,
                    "reason": t.reason
                }
                for t in stop_triggers
            ],
            "diversification": div_analysis,
            "recommendations": self._generate_recommendations(
                risk_level, div_analysis, stop_triggers
            )
        }
    
    def _calculate_risk_metrics(self, positions: List[Position]) -> RiskMetrics:
        """计算风险指标"""
        if not positions:
            return RiskMetrics(
                total_exposure=0.0,
                spot_ratio=0.0,
                var_95=0.0,
                var_99=0.0,
                max_drawdown=0.0,
                sharpe_ratio=0.0,
                diversification_score=0.0,
                risk_level=RiskLevel.LOW
            )
        
        total_exposure = sum(p.count * p.current_price for p in positions)
        spot_ratio = self.position_manager.get_spot_ratio()
        
        # 计算VaR
        if self.returns_history:
            returns_array = np.array(self.returns_history)
            var_95 = self.var_calculator.calculate_var(returns_array, total_exposure)
            var_99 = self.var_calculator.calculate_var(
                returns_array, total_exposure
            )
            # 调整置信水平到99%
            var_99 = var_95 * 1.5
        else:
            var_95 = total_exposure * 0.05
            var_99 = total_exposure * 0.1
        
        # 分散度评分
        div_analysis = self.diversification_analyzer.analyze(positions)
        
        return RiskMetrics(
            total_exposure=total_exposure,
            spot_ratio=spot_ratio,
            var_95=var_95,
            var_99=var_99,
            max_drawdown=0.0,  # 需要历史数据
            sharpe_ratio=0.0,  # 需要历史数据
            diversification_score=div_analysis["score"],
            risk_level=RiskLevel.LOW
        )
    
    def _determine_risk_level(self, metrics: RiskMetrics, 
                             div_analysis: Dict[str, Any],
                             stop_triggers: List[StopLossTrigger]) -> RiskLevel:
        """确定风险等级"""
        # 止损触发
        if len(stop_triggers) > 0:
            return RiskLevel.CRITICAL
        
        # Spot比例过高
        if metrics.spot_ratio > self.config.max_spot_ratio * 0.9:
            return RiskLevel.HIGH
        
        # 分散度不足
        if not div_analysis["is_diversified"]:
            return RiskLevel.MEDIUM
        
        # VaR过高
        if metrics.var_95 > metrics.total_exposure * 0.1:
            return RiskLevel.MEDIUM
        
        return RiskLevel.LOW
    
    def get_provider_risk_adjustment(self, provider: CloudProvider) -> float:
        """
        获取云服务商的风险调整系数
        
        Args:
            provider: 云服务商
            
        Returns:
            风险调整系数（<1表示风险较低，>1表示风险较高）
        """
        params = self.provider_risk_params.get(
            provider, self.provider_risk_params[CloudProvider.AWS]
        )
        return params['risk_multiplier']
    
    def check_alibaba_stopped_mode_eligibility(self, position: Position) -> Dict[str, Any]:
        """
        检查阿里云节省停机模式的适用性
        
        阿里云特有功能：当中断发生时，可以将实例进入节省停机模式，
        保留数据但停止计算计费，降低损失。
        
        Args:
            position: 仓位信息
            
        Returns:
            节省停机模式适用性分析
        """
        if position.provider != CloudProvider.ALIBABA:
            return {"eligible": False, "reason": "仅阿里云支持节省停机模式"}
        
        params = self.provider_risk_params[CloudProvider.ALIBABA]
        
        # 计算潜在节省
        current_cost = position.count * position.current_price
        storage_cost = current_cost * 0.05  # 存储费用约为计算费用的5%
        potential_savings = current_cost - storage_cost
        
        return {
            "eligible": True,
            "reason": "阿里云支持节省停机模式",
            "current_hourly_cost": current_cost,
            "storage_hourly_cost": storage_cost,
            "potential_hourly_savings": potential_savings,
            "protection_period_hours": params['protection_period'],
            "interruption_notice_minutes": params['interruption_notice'],
        }
    
    def _generate_recommendations(self, risk_level: RiskLevel,
                                  div_analysis: Dict[str, Any],
                                  stop_triggers: List[StopLossTrigger]) -> List[str]:
        """生成风险建议"""
        recommendations = []
        
        if risk_level == RiskLevel.CRITICAL:
            recommendations.append("风险等级：严重，建议立即减仓或平仓")
        elif risk_level == RiskLevel.HIGH:
            recommendations.append("风险等级：高，建议降低Spot比例")
        elif risk_level == RiskLevel.MEDIUM:
            recommendations.append("风险等级：中等，建议优化仓位配置")
        else:
            recommendations.append("风险等级：低，当前配置良好")
        
        # 分散度建议
        recommendations.extend(
            self.diversification_analyzer.get_recommendations(div_analysis)
        )
        
        # 止损建议
        if stop_triggers:
            recommendations.append(f"有{len(stop_triggers)}个仓位触发止损，建议立即处理")
        
        return recommendations
    
    def record_return(self, return_value: float) -> None:
        """记录收益（用于VaR计算）"""
        self.returns_history.append(return_value)
        # 保持最近1000条记录
        if len(self.returns_history) > 1000:
            self.returns_history = self.returns_history[-1000:]
    
    def get_position_summary(self) -> Dict[str, Any]:
        """获取仓位摘要"""
        positions = list(self.position_manager.positions.values())
        
        return {
            "total_positions": len(positions),
            "total_exposure": self.position_manager.spot_exposure,
            "spot_ratio": self.position_manager.get_spot_ratio(),
            "total_unrealized_pnl": self.position_manager.get_total_pnl(),
            "by_provider": {
                k.value: sum(p.count * p.current_price for p in v)
                for k, v in self.position_manager.get_positions_by_provider().items()
            }
        }


if __name__ == "__main__":
    # 测试风险管理模块
    from config import CloudProvider
    
    risk_manager = RiskManager()
    risk_manager.set_capital(10000.0)
    
    # 添加测试仓位
    print("\n=== 添加仓位 ===")
    position1 = Position(
        provider=CloudProvider.AWS,
        region="us-east-1",
        instance_type="m5.large",
        count=5,
        entry_price=0.05,
        current_price=0.05,
        entry_time=datetime.now()
    )
    
    success, reason = risk_manager.add_position(position1)
    print(f"添加仓位1: {success}, {reason}")
    
    position2 = Position(
        provider=CloudProvider.AZURE,
        region="eastus",
        instance_type="Standard_D2s_v3",
        count=3,
        entry_price=0.06,
        current_price=0.06,
        entry_time=datetime.now()
    )
    
    success, reason = risk_manager.add_position(position2)
    print(f"添加仓位2: {success}, {reason}")
    
    # 风险检查
    print("\n=== 风险检查 ===")
    price_data = {
        "aws:us-east-1:m5.large": 0.055,
        "azure:eastus:Standard_D2s_v3": 0.065
    }
    on_demand_prices = {
        "aws:us-east-1:m5.large": 0.096,
        "azure:eastus:Standard_D2s_v3": 0.096
    }
    
    risk_check = risk_manager.check_risk(price_data, on_demand_prices)
    print(f"风险等级: {risk_check['risk_level']}")
    print(f"Spot比例: {risk_check['risk_metrics']['spot_ratio']:.2%}")
    print(f"VaR 95%: ${risk_check['risk_metrics']['var_95']:.2f}")
    print(f"分散度评分: {risk_check['risk_metrics']['diversification_score']:.2f}")
    
    print("\n建议:")
    for rec in risk_check['recommendations']:
        print(f"  - {rec}")
    
    # 仓位摘要
    print("\n=== 仓位摘要 ===")
    summary = risk_manager.get_position_summary()
    print(f"总仓位: {summary['total_positions']}")
    print(f"总敞口: ${summary['total_exposure']:.2f}")
    print(f"未实现盈亏: ${summary['total_unrealized_pnl']:.2f}")
