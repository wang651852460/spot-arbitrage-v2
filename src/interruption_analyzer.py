"""
中断分析模块 - 增强版Spot实例套利量化模型

提供中断概率分析和预测功能：
- Kaplan-Meier生存分析
- Cox比例风险模型
- 实时中断预警
- 多维度可靠性评分
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
from loguru import logger

# 尝试导入生存分析库
try:
    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import logrank_test
    LIFELINES_AVAILABLE = True
except ImportError:
    LIFELINES_AVAILABLE = False
    logger.warning("lifelines未安装，生存分析功能受限")

from config import ConfigManager, get_config_manager, CloudProvider, InterruptionConfig
from data_collector import InterruptionEvent


@dataclass
class SurvivalCurve:
    """生存曲线数据"""
    timeline: np.ndarray
    survival_prob: np.ndarray
    confidence_lower: np.ndarray
    confidence_upper: np.ndarray
    median_survival_time: float


@dataclass
class InterruptionRisk:
    """中断风险评估"""
    provider: CloudProvider
    region: str
    instance_type: str
    current_risk_score: float  # 0-1
    hourly_interruption_prob: float
    daily_interruption_prob: float
    weekly_interruption_prob: float
    reliability_score: float  # 0-100
    alert_level: str  # low, medium, high, critical
    factors: Dict[str, float]


@dataclass
class ReliabilityMetrics:
    """可靠性指标"""
    mtbf: float  # 平均故障间隔时间（小时）
    mttr: float  # 平均修复时间（小时）
    availability: float  # 可用性百分比
    failure_rate: float  # 故障率（每小时）
    reliability_score: float  # 综合可靠性评分


class KaplanMeierAnalyzer:
    """
    Kaplan-Meier生存分析器
    
    估计Spot实例的生存函数（不被中断的概率）。
    """
    
    def __init__(self):
        self.fitter = KaplanMeierFitter() if LIFELINES_AVAILABLE else None
        self.survival_curves: Dict[str, SurvivalCurve] = {}
    
    def fit(self, durations: np.ndarray, event_observed: np.ndarray,
            label: str = "Survival") -> SurvivalCurve:
        """
        拟合生存曲线
        
        Args:
            durations: 持续时间数组（小时）
            event_observed: 事件是否发生（1=中断，0=删失）
            label: 曲线标签
            
        Returns:
            生存曲线数据
        """
        if not LIFELINES_AVAILABLE:
            # 简化实现
            return self._simple_survival_curve(durations, event_observed)
        
        self.fitter.fit(durations, event_observed, label=label)
        
        # 提取生存曲线数据
        timeline = self.fitter.timeline
        survival_prob = self.fitter.survival_function_[label].values
        
        # 获取置信区间
        conf_int = self.fitter.confidence_interval_
        lower = conf_int[f"{label}_lower_0.95"].values
        upper = conf_int[f"{label}_upper_0.95"].values
        
        # 计算中位生存时间
        median_time = self.fitter.median_survival_time_
        
        curve = SurvivalCurve(
            timeline=timeline,
            survival_prob=survival_prob,
            confidence_lower=lower,
            confidence_upper=upper,
            median_survival_time=median_time if not np.isnan(median_time) else timeline[-1]
        )
        
        self.survival_curves[label] = curve
        return curve
    
    def _simple_survival_curve(self, durations: np.ndarray, 
                               event_observed: np.ndarray) -> SurvivalCurve:
        """简化的生存曲线计算（当lifelines不可用时）"""
        # 按持续时间排序
        sorted_indices = np.argsort(durations)
        sorted_durations = durations[sorted_indices]
        sorted_events = event_observed[sorted_indices]
        
        # 计算生存概率
        n = len(durations)
        survival_prob = np.ones(n)
        
        for i in range(1, n):
            at_risk = n - i
            if at_risk > 0:
                survival_prob[i] = survival_prob[i-1] * (1 - sorted_events[i] / at_risk)
        
        # 计算中位生存时间
        median_idx = np.argmin(np.abs(survival_prob - 0.5))
        median_time = sorted_durations[median_idx]
        
        return SurvivalCurve(
            timeline=sorted_durations,
            survival_prob=survival_prob,
            confidence_lower=survival_prob * 0.9,
            confidence_upper=np.minimum(survival_prob * 1.1, 1.0),
            median_survival_time=median_time
        )
    
    def predict_survival_probability(self, time_hours: float, label: str = "Survival") -> float:
        """
        预测在给定时间的生存概率
        
        Args:
            time_hours: 时间（小时）
            label: 曲线标签
            
        Returns:
            生存概率
        """
        if label not in self.survival_curves:
            return 0.5
        
        curve = self.survival_curves[label]
        
        # 插值
        if time_hours <= curve.timeline[0]:
            return float(curve.survival_prob[0])
        elif time_hours >= curve.timeline[-1]:
            return float(curve.survival_prob[-1])
        
        idx = np.searchsorted(curve.timeline, time_hours)
        if idx == 0:
            return float(curve.survival_prob[0])
        
        # 线性插值
        t0, t1 = curve.timeline[idx-1], curve.timeline[idx]
        p0, p1 = curve.survival_prob[idx-1], curve.survival_prob[idx]
        
        return float(p0 + (p1 - p0) * (time_hours - t0) / (t1 - t0))
    
    def compare_groups(self, durations_a: np.ndarray, events_a: np.ndarray,
                      durations_b: np.ndarray, events_b: np.ndarray) -> Dict[str, Any]:
        """
        比较两组的生存曲线
        
        Returns:
            比较结果字典
        """
        if not LIFELINES_AVAILABLE:
            return {"error": "lifelines库未安装"}
        
        result = logrank_test(durations_a, durations_b, events_a, events_b)
        
        return {
            "test_statistic": result.test_statistic,
            "p_value": result.p_value,
            "significant": result.p_value < 0.05
        }


class CoxHazardAnalyzer:
    """
    Cox比例风险模型分析器
    
    分析影响中断风险的协变量。
    """
    
    def __init__(self):
        self.fitter = CoxPHFitter() if LIFELINES_AVAILABLE else None
        self.is_fitted = False
        self.hazard_ratios: Optional[Dict[str, float]] = None
    
    def fit(self, df: pd.DataFrame, duration_col: str = 'duration',
           event_col: str = 'event', covariates: Optional[List[str]] = None) -> None:
        """
        拟合Cox模型
        
        Args:
            df: 数据框，包含持续时间、事件和协变量
            duration_col: 持续时间列名
            event_col: 事件列名
            covariates: 协变量列表
        """
        if not LIFELINES_AVAILABLE:
            logger.warning("lifelines未安装，跳过Cox模型拟合")
            return
        
        if covariates is None:
            covariates = [col for col in df.columns 
                         if col not in [duration_col, event_col]]
        
        try:
            self.fitter.fit(df[[duration_col, event_col] + covariates], 
                           duration_col=duration_col, event_col=event_col)
            
            # 提取风险比
            self.hazard_ratios = self.fitter.hazard_ratios_.to_dict()
            self.is_fitted = True
            
            logger.info("Cox模型拟合完成")
            logger.info(f"协变量: {covariates}")
            
        except Exception as e:
            logger.error(f"Cox模型拟合失败: {e}")
    
    def predict_partial_hazard(self, covariates: pd.DataFrame) -> np.ndarray:
        """预测偏风险"""
        if not self.is_fitted or not LIFELINES_AVAILABLE:
            return np.ones(len(covariates))
        
        return self.fitter.predict_partial_hazard(covariates)
    
    def get_hazard_ratios(self) -> Optional[Dict[str, float]]:
        """获取风险比"""
        return self.hazard_ratios


class InterruptionAnalyzer:
    """
    中断分析器
    
    综合分析中断风险，提供实时预警。
    支持多云服务商，包括阿里云的5分钟中断通知和1小时保护期。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = (config_manager or get_config_manager()).get_config().strategy.interruption
        self.km_analyzer = KaplanMeierAnalyzer()
        self.cox_analyzer = CoxHazardAnalyzer()
        
        # 历史中断数据
        self.interruption_history: List[InterruptionEvent] = []
        
        # 风险缓存
        self.risk_cache: Dict[str, InterruptionRisk] = {}
        self.cache_timestamp: Optional[datetime] = None
        
        # 各云服务商中断参数配置
        self.provider_interruption_params = {
            CloudProvider.AWS: {
                'notice_minutes': 2,       # AWS 2分钟中断通知
                'protection_hours': 0,     # AWS无保护期
                'detection_interval': 1,    # 检测频率（分钟）
                'base_survival_24h': 0.95, # 24小时基础生存概率
            },
            CloudProvider.AZURE: {
                'notice_minutes': 30,      # Azure 30秒通知（按分钟计约0.5）
                'protection_hours': 0,
                'detection_interval': 5,
                'base_survival_24h': 0.96,
            },
            CloudProvider.GCP: {
                'notice_minutes': 30,      # GCP 30秒通知
                'protection_hours': 0,
                'detection_interval': 1,
                'base_survival_24h': 0.94,
            },
            CloudProvider.ALIBABA: {
                'notice_minutes': 5,       # 阿里云5分钟中断通知
                'protection_hours': 1,     # 阿里云1小时保护期（可选）
                'detection_interval': 5,    # 每5分钟检测一次
                'base_survival_24h': 0.96, # 生存概率较高（保护期加持）
            },
        }
    
    def add_interruption_events(self, events: List[InterruptionEvent]) -> None:
        """添加中断事件到历史记录"""
        self.interruption_history.extend(events)
        # 清空缓存
        self.risk_cache = {}
        self.cache_timestamp = None
    
    def analyze_survival(self, provider: Optional[CloudProvider] = None,
                        region: Optional[str] = None,
                        instance_type: Optional[str] = None) -> SurvivalCurve:
        """
        分析生存曲线
        
        Args:
            provider: 云服务商筛选
            region: 区域筛选
            instance_type: 实例类型筛选
            
        Returns:
            生存曲线
        """
        # 筛选事件
        filtered_events = self.interruption_history
        
        if provider:
            filtered_events = [e for e in filtered_events if e.provider == provider]
        if region:
            filtered_events = [e for e in filtered_events if e.region == region]
        if instance_type:
            filtered_events = [e for e in filtered_events if e.instance_type == instance_type]
        
        if len(filtered_events) < 5:
            logger.warning(f"事件数量不足 ({len(filtered_events)})，使用默认参数")
            # 返回默认曲线
            return SurvivalCurve(
                timeline=np.array([0, 24, 48, 72, 168]),
                survival_prob=np.array([1.0, 0.95, 0.90, 0.85, 0.75]),
                confidence_lower=np.array([1.0, 0.90, 0.85, 0.80, 0.70]),
                confidence_upper=np.array([1.0, 1.0, 0.95, 0.90, 0.80]),
                median_survival_time=72.0
            )
        
        # 准备生存分析数据
        durations = np.array([e.duration_minutes or 60 for e in filtered_events]) / 60  # 转换为小时
        events_observed = np.ones(len(filtered_events))  # 所有都是中断事件
        
        label = f"{provider.value if provider else 'all'}_{region or 'all'}_{instance_type or 'all'}"
        return self.km_analyzer.fit(durations, events_observed, label)
    
    def calculate_reliability_metrics(self, events: List[InterruptionEvent]) -> ReliabilityMetrics:
        """
        计算可靠性指标
        
        Args:
            events: 中断事件列表
            
        Returns:
            可靠性指标
        """
        if not events:
            return ReliabilityMetrics(
                mtbf=168,  # 默认1周
                mttr=0.5,
                availability=99.5,
                failure_rate=1/168,
                reliability_score=80.0
            )
        
        # 计算MTBF（简化计算）
        total_hours = 720  # 假设30天数据
        num_failures = len(events)
        mtbf = total_hours / max(num_failures, 1)
        
        # 计算MTTR
        durations = [e.duration_minutes for e in events if e.duration_minutes]
        mttr = np.mean(durations) / 60 if durations else 0.5  # 小时
        
        # 计算可用性
        downtime = sum(durations) / 60 if durations else 0  # 小时
        availability = (1 - downtime / total_hours) * 100
        
        # 故障率
        failure_rate = num_failures / total_hours
        
        # 综合可靠性评分
        reliability_score = min(100, availability * 0.8 + (mtbf / 10) * 0.2)
        
        return ReliabilityMetrics(
            mtbf=mtbf,
            mttr=mttr,
            availability=availability,
            failure_rate=failure_rate,
            reliability_score=reliability_score
        )
    
    def assess_interruption_risk(self, provider: CloudProvider, region: str,
                                 instance_type: str, 
                                 current_price: Optional[float] = None,
                                 current_time: Optional[datetime] = None) -> InterruptionRisk:
        """
        评估中断风险
        
        Args:
            provider: 云服务商
            region: 区域
            instance_type: 实例类型
            current_price: 当前价格
            current_time: 当前时间
            
        Returns:
            中断风险评估
        """
        cache_key = f"{provider.value}:{region}:{instance_type}"
        current_time = current_time or datetime.now()
        
        # 检查缓存
        if (cache_key in self.risk_cache and self.cache_timestamp and
            (current_time - self.cache_timestamp).seconds < 300):  # 5分钟缓存
            return self.risk_cache[cache_key]
        
        # 筛选相关事件
        relevant_events = [
            e for e in self.interruption_history
            if e.provider == provider and e.region == region and e.instance_type == instance_type
        ]
        
        # 分析生存曲线
        survival_curve = self.analyze_survival(provider, region, instance_type)
        
        # 计算各时间段的生存概率
        hourly_prob = 1 - survival_curve.survival_prob[
            min(1, len(survival_curve.survival_prob) - 1)
        ]
        daily_prob = 1 - self.km_analyzer.predict_survival_probability(24, cache_key)
        weekly_prob = 1 - self.km_analyzer.predict_survival_probability(168, cache_key)
        
        # 计算可靠性指标
        metrics = self.calculate_reliability_metrics(relevant_events)
        
        # 计算风险评分（0-1）
        base_risk = daily_prob
        
        # 云服务商特定因子
        provider_params = self.provider_interruption_params.get(
            provider, self.provider_interruption_params[CloudProvider.AWS]
        )
        
        # 保护期因子：阿里云有1小时保护期，保护期内不中断
        protection_factor = 1.0
        if provider_params['protection_hours'] > 0:
            # 如果实例运行时间在保护期内，风险降低
            protection_factor = 0.3  # 保护期内风险大幅降低
        
        # 中断通知时间因子：通知时间越长，应对时间越充分
        notice_factor = 1.0 - min(0.3, provider_params['notice_minutes'] / 20)
        
        # 时间因子
        hour = current_time.hour
        time_factor = 1.0
        if 9 <= hour <= 17:  # 工作时间
            time_factor = 1.2
        elif 0 <= hour <= 6:  # 深夜
            time_factor = 0.8
        
        # 价格因子
        price_factor = 1.0
        if current_price:
            # 价格越高，风险越低（简单假设）
            price_factor = max(0.5, 1 - current_price / 10)
        
        # 历史因子
        history_factor = 1.0
        if len(relevant_events) > 10:
            history_factor = 1.3
        elif len(relevant_events) < 3:
            history_factor = 0.7
        
        # 综合风险评分
        risk_score = min(1.0, base_risk * time_factor * price_factor * 
                        history_factor * protection_factor * notice_factor)
        
        # 确定预警级别
        if risk_score < 0.2:
            alert_level = "low"
        elif risk_score < 0.4:
            alert_level = "medium"
        elif risk_score < 0.6:
            alert_level = "high"
        else:
            alert_level = "critical"
        
        risk = InterruptionRisk(
            provider=provider,
            region=region,
            instance_type=instance_type,
            current_risk_score=risk_score,
            hourly_interruption_prob=float(hourly_prob),
            daily_interruption_prob=float(daily_prob),
            weekly_interruption_prob=float(weekly_prob),
            reliability_score=metrics.reliability_score,
            alert_level=alert_level,
            factors={
                "time_factor": time_factor,
                "price_factor": price_factor,
                "history_factor": history_factor,
                "base_risk": base_risk,
                "protection_factor": protection_factor,
                "notice_factor": notice_factor,
                "notice_minutes": provider_params['notice_minutes'],
                "protection_hours": provider_params['protection_hours'],
            }
        )
        
        # 更新缓存
        self.risk_cache[cache_key] = risk
        self.cache_timestamp = current_time
        
        return risk
    
    def check_alerts(self, risk_threshold: Optional[float] = None) -> List[InterruptionRisk]:
        """
        检查需要预警的风险
        
        Args:
            risk_threshold: 风险阈值，None则使用配置值
            
        Returns:
            需要预警的风险列表
        """
        threshold = risk_threshold or self.config.alert_threshold
        
        alerts = []
        for risk in self.risk_cache.values():
            if risk.current_risk_score >= threshold:
                alerts.append(risk)
        
        # 按风险评分排序
        alerts.sort(key=lambda x: x.current_risk_score, reverse=True)
        
        return alerts
    
    def get_reliability_ranking(self) -> List[Tuple[str, float]]:
        """
        获取可靠性排名
        
        Returns:
            (实例标识, 可靠性评分)列表，按评分降序
        """
        rankings = []
        for key, risk in self.risk_cache.items():
            rankings.append((key, risk.reliability_score))
        
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings
    
    def generate_risk_report(self) -> Dict[str, Any]:
        """
        生成风险报告
        
        Returns:
            风险报告字典
        """
        if not self.risk_cache:
            return {"error": "没有可用的风险数据"}
        
        risks = list(self.risk_cache.values())
        
        # 统计
        avg_risk = np.mean([r.current_risk_score for r in risks])
        avg_reliability = np.mean([r.reliability_score for r in risks])
        
        alert_counts = defaultdict(int)
        for r in risks:
            alert_counts[r.alert_level] += 1
        
        # 高风险实例
        high_risk = [r for r in risks if r.alert_level in ['high', 'critical']]
        high_risk.sort(key=lambda x: x.current_risk_score, reverse=True)
        
        return {
            "summary": {
                "total_instances": len(risks),
                "average_risk_score": float(avg_risk),
                "average_reliability_score": float(avg_reliability),
                "alert_distribution": dict(alert_counts)
            },
            "high_risk_instances": [
                {
                    "provider": r.provider.value,
                    "region": r.region,
                    "instance_type": r.instance_type,
                    "risk_score": r.current_risk_score,
                    "daily_prob": r.daily_interruption_prob,
                    "alert_level": r.alert_level
                }
                for r in high_risk[:10]
            ],
            "recommendations": self._generate_recommendations(high_risk)
        }
    
    def _generate_recommendations(self, high_risk: List[InterruptionRisk]) -> List[str]:
        """生成建议"""
        recommendations = []
        
        if not high_risk:
            recommendations.append("当前风险水平正常，继续监控")
            return recommendations
        
        # 按云服务商分组
        by_provider = defaultdict(list)
        for r in high_risk:
            by_provider[r.provider].append(r)
        
        for provider, risks in by_provider.items():
            if len(risks) > 3:
                recommendations.append(
                    f"{provider.value.upper()} 有 {len(risks)} 个高风险实例，"
                    f"建议分散到其他云服务商"
                )
        
        # 按区域分组
        by_region = defaultdict(list)
        for r in high_risk:
            by_region[r.region].append(r)
        
        for region, risks in by_region.items():
            if len(risks) > 2:
                recommendations.append(
                    f"区域 {region} 有 {len(risks)} 个高风险实例，"
                    f"建议分散到其他区域"
                )
        
        if len(recommendations) == 0:
            recommendations.append("建议增加实例分散度以降低整体风险")
        
        return recommendations


if __name__ == "__main__":
    # 测试中断分析模块
    from data_collector import DataCollector
    from datetime import datetime, timedelta
    
    # 创建分析器
    analyzer = InterruptionAnalyzer()
    
    # 生成测试数据
    collector = DataCollector()
    end_time = datetime.now()
    start_time = end_time - timedelta(days=30)
    
    # 采集中断事件
    events = collector.collect_interruption_history(
        CloudProvider.AWS, "us-east-1", "m5.large", start_time, end_time
    )
    
    print(f"\n采集到 {len(events)} 条中断事件")
    
    # 添加事件
    analyzer.add_interruption_events(events)
    
    # 分析生存曲线
    print("\n=== 生存分析 ===")
    curve = analyzer.analyze_survival(CloudProvider.AWS, "us-east-1", "m5.large")
    print(f"中位生存时间: {curve.median_survival_time:.1f} 小时")
    print(f"24小时生存概率: {analyzer.km_analyzer.predict_survival_probability(24):.2%}")
    print(f"72小时生存概率: {analyzer.km_analyzer.predict_survival_probability(72):.2%}")
    
    # 评估风险
    print("\n=== 风险评估 ===")
    risk = analyzer.assess_interruption_risk(
        CloudProvider.AWS, "us-east-1", "m5.large", current_price=0.05
    )
    print(f"当前风险评分: {risk.current_risk_score:.2%}")
    print(f"每小时中断概率: {risk.hourly_interruption_prob:.2%}")
    print(f"每日中断概率: {risk.daily_interruption_prob:.2%}")
    print(f"可靠性评分: {risk.reliability_score:.1f}")
    print(f"预警级别: {risk.alert_level}")
    
    # 生成报告
    print("\n=== 风险报告 ===")
    report = analyzer.generate_risk_report()
    print(f"平均风险评分: {report['summary']['average_risk_score']:.2%}")
    print(f"平均可靠性评分: {report['summary']['average_reliability_score']:.1f}")
    print(f"预警分布: {report['summary']['alert_distribution']}")
    print(f"\n建议:")
    for rec in report['recommendations']:
        print(f"  - {rec}")
