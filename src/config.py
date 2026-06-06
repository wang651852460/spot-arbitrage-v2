"""
配置模块 - 增强版Spot实例套利量化模型配置

提供完整的配置管理，包括云服务商、实例类型、区域、策略参数等配置。
支持YAML配置文件加载和环境变量覆盖。
"""

import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Union
from enum import Enum
from pathlib import Path
import logging
from loguru import logger


class CloudProvider(Enum):
    """云服务商枚举"""
    AWS = "aws"
    AZURE = "azure"
    GCP = "gcp"
    ALIBABA = "alibaba"
    TENCENT = "tencent"


class InstanceType(Enum):
    """实例类型枚举"""
    GPU = "gpu"
    CPU = "cpu"
    ARM = "arm"
    INTEL = "intel"
    AMD = "amd"
    FPGA = "fpga"


class StrategyMode(Enum):
    """策略运行模式"""
    BACKTEST = "backtest"
    LIVE = "live"
    TRAIN = "train"
    DASHBOARD = "dashboard"


@dataclass
class TimescaleDBConfig:
    """TimescaleDB配置"""
    enabled: bool = False
    host: str = "localhost"
    port: int = 5432
    database: str = "spot_arbitrage"
    user: str = "postgres"
    password: Optional[str] = None
    ssl_mode: str = "prefer"
    connect_timeout: int = 10


@dataclass
class DatabaseConfig:
    """数据库配置"""
    cache_path: str = "data/cache.db"
    max_connections: int = 10
    timeout: int = 30
    timescale: TimescaleDBConfig = field(default_factory=TimescaleDBConfig)


@dataclass
class LoggingConfig:
    """日志配置"""
    level: str = "INFO"
    format: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name} | {message}"
    file_path: str = "logs/spot_arbitrage.log"
    rotation: str = "10 MB"
    retention: str = "30 days"
    console_output: bool = True


@dataclass
class AWSConfig:
    """AWS配置"""
    enabled: bool = True
    access_key_id: Optional[str] = None
    secret_access_key: Optional[str] = None
    region: str = "us-east-1"
    regions: List[str] = field(default_factory=lambda: [
        "us-east-1", "us-east-2", "us-west-1", "us-west-2",
        "eu-west-1", "eu-west-2", "eu-central-1",
        "ap-southeast-1", "ap-northeast-1", "ap-south-1"
    ])


@dataclass
class AzureConfig:
    """Azure配置"""
    enabled: bool = True
    subscription_id: Optional[str] = None
    tenant_id: Optional[str] = None
    client_id: Optional[str] = None
    client_secret: Optional[str] = None
    regions: List[str] = field(default_factory=lambda: [
        "eastus", "westus2", "westeurope", "southeastasia",
        "japaneast", "brazilsouth", "australiaeast"
    ])


@dataclass
class GCPConfig:
    """GCP配置"""
    enabled: bool = True
    project_id: Optional[str] = None
    credentials_path: Optional[str] = None
    regions: List[str] = field(default_factory=lambda: [
        "us-central1", "us-east1", "us-west1",
        "europe-west1", "europe-west2",
        "asia-east1", "asia-southeast1"
    ])


@dataclass
class AlibabaConfig:
    """阿里云配置"""
    enabled: bool = True
    access_key_id: Optional[str] = None
    access_key_secret: Optional[str] = None
    region_id: str = "cn-hangzhou"
    regions: List[str] = field(default_factory=lambda: [
        "cn-hangzhou", "cn-shanghai", "cn-beijing", "cn-shenzhen",
        "cn-hongkong", "ap-southeast-1", "us-west-1", "us-east-1",
        "eu-central-1"
    ])
    # 中断通知时间（分钟）
    interruption_notice_minutes: int = 5
    # 保护期选项（小时），0表示无保护期
    protection_period_hours: int = 0
    # 检测频率（分钟）
    detection_interval_minutes: int = 5
    # 货币：中国站CNY，国际站USD
    currency: str = "CNY"
    # 节省停机模式（阿里云特有功能）
    enable_stopped_mode: bool = True


@dataclass
class InstanceConfig:
    """实例配置"""
    name: str
    provider: CloudProvider
    instance_type: InstanceType
    vcpus: int
    memory_gb: float
    gpu_count: int = 0
    gpu_type: Optional[str] = None
    baseline_price: float = 0.0
    max_spot_price: float = 10.0


@dataclass
class PricePredictionConfig:
    """价格预测配置"""
    models: List[str] = field(default_factory=lambda: ["random_forest", "xgboost", "lstm"])
    ensemble_method: str = "weighted_average"  # weighted_average, voting, stacking
    auto_select: bool = True
    validation_split: float = 0.2
    lookback_window: int = 168  # 7天 * 24小时
    forecast_horizon: int = 24  # 预测未来24小时
    
    # RandomForest参数
    rf_n_estimators: int = 100
    rf_max_depth: int = 10
    
    # XGBoost参数
    xgb_n_estimators: int = 100
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.1
    
    # LSTM参数
    lstm_hidden_size: int = 64
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_epochs: int = 50
    lstm_batch_size: int = 32


@dataclass
class InterruptionConfig:
    """中断分析配置"""
    use_kaplan_meier: bool = True
    use_cox_model: bool = True
    enable_realtime_alert: bool = True
    alert_threshold: float = 0.3  # 中断概率阈值
    reliability_dimensions: List[str] = field(default_factory=lambda: [
        "time_of_day", "day_of_week", "region", "instance_type", "price_level"
    ])
    survival_analysis_bins: int = 50


@dataclass
class SchedulerConfig:
    """调度优化配置"""
    optimization_method: str = "linear_programming"  # linear_programming, genetic_algorithm
    enable_dynamic_rescheduling: bool = True
    rescheduling_interval_minutes: int = 15
    enable_cross_cloud: bool = True
    
    # 遗传算法参数
    ga_population_size: int = 100
    ga_generations: int = 50
    ga_mutation_rate: float = 0.1
    ga_crossover_rate: float = 0.8
    
    # 优化目标权重
    cost_weight: float = 0.5
    reliability_weight: float = 0.3
    latency_weight: float = 0.2


@dataclass
class RiskManagerConfig:
    """风险管理配置"""
    max_spot_ratio: float = 0.8  # 最大Spot实例比例
    stop_loss_threshold: float = 2.0  # 止损阈值（倍数）
    min_diversification_score: float = 0.6  # 最小分散度评分
    
    # 分散度配置
    min_az_count: int = 2  # 最小可用区数量
    min_region_count: int = 1  # 最小区域数量
    min_cloud_count: int = 1  # 最小云服务商数量
    
    # VaR配置
    var_confidence_level: float = 0.95
    var_time_horizon: int = 1  # 天
    var_method: str = "historical"  # historical, parametric, monte_carlo
    
    # 熔断机制
    circuit_breaker_enabled: bool = True
    circuit_breaker_threshold: int = 5  # 连续失败次数
    circuit_breaker_timeout: int = 300  # 熔断恢复时间（秒）


@dataclass
class ExecutorConfig:
    """执行器配置"""
    mode: str = "simulation"  # simulation, production
    dry_run: bool = True
    max_concurrent_requests: int = 10
    request_timeout: int = 30
    retry_attempts: int = 3
    retry_delay: float = 1.0
    enable_rollback: bool = True


@dataclass
class VisualizationConfig:
    """可视化配置"""
    backend: str = "matplotlib"  # matplotlib, plotly, both
    default_figsize: tuple = field(default_factory=lambda: (12, 6))
    color_palette: str = "viridis"
    save_format: str = "png"
    dpi: int = 150
    interactive: bool = True


@dataclass
class DashboardConfig:
    """Web仪表板配置"""
    framework: str = "streamlit"  # streamlit, flask
    host: str = "0.0.0.0"
    port: int = 8501
    refresh_interval: int = 30  # 秒
    enable_authentication: bool = False
    username: Optional[str] = None
    password: Optional[str] = None


@dataclass
class BacktestConfig:
    """回测配置"""
    initial_capital: float = 10000.0
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    
    # 蒙特卡洛模拟参数
    monte_carlo_enabled: bool = True
    monte_carlo_iterations: int = 1000
    
    # 敏感性分析
    sensitivity_enabled: bool = True
    sensitivity_parameters: List[str] = field(default_factory=lambda: [
        "max_spot_ratio", "stop_loss_threshold", "alert_threshold"
    ])
    
    # 报告生成
    report_format: str = "html"  # html, pdf, both
    report_path: str = "results/backtest_report"


@dataclass
class StrategyConfig:
    """策略配置"""
    name: str = "SpotArbitrageV2"
    version: str = "2.0.0"
    mode: StrategyMode = StrategyMode.BACKTEST
    
    # 套利参数
    min_price_diff_percent: float = 10.0  # 最小价格差异百分比
    min_savings_percent: float = 20.0  # 最小节省百分比
    holding_period_hours: int = 1  # 持有期（小时）
    
    # 价格预测
    price_prediction: PricePredictionConfig = field(default_factory=PricePredictionConfig)
    
    # 中断分析
    interruption: InterruptionConfig = field(default_factory=InterruptionConfig)
    
    # 调度优化
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    
    # 风险管理
    risk_manager: RiskManagerConfig = field(default_factory=RiskManagerConfig)
    
    # 执行器
    executor: ExecutorConfig = field(default_factory=ExecutorConfig)


@dataclass
class AppConfig:
    """应用主配置"""
    # 基础配置
    project_name: str = "SpotArbitrageV2"
    version: str = "2.0.0"
    debug: bool = False
    
    # 路径配置
    base_path: Path = field(default_factory=lambda: Path("/workspace/spot_arbitrage_v2"))
    data_path: Path = field(default_factory=lambda: Path("data"))
    log_path: Path = field(default_factory=lambda: Path("logs"))
    result_path: Path = field(default_factory=lambda: Path("results"))
    
    # 子配置
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    aws: AWSConfig = field(default_factory=AWSConfig)
    azure: AzureConfig = field(default_factory=AzureConfig)
    gcp: GCPConfig = field(default_factory=GCPConfig)
    alibaba: AlibabaConfig = field(default_factory=AlibabaConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    
    # 实例定义
    instances: List[InstanceConfig] = field(default_factory=list)


class ConfigManager:
    """
    配置管理器
    
    负责加载、验证和管理应用配置。
    支持从YAML文件加载和环境变量覆盖。
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器
        
        Args:
            config_path: YAML配置文件路径，如果为None则使用默认配置
        """
        self.config = AppConfig()
        self._load_default_instances()
        
        if config_path and os.path.exists(config_path):
            self.load_from_yaml(config_path)
        
        self._apply_env_overrides()
        self._setup_logging()
    
    def _load_default_instances(self) -> None:
        """加载默认实例配置"""
        default_instances = [
            # AWS GPU实例
            InstanceConfig("p3.2xlarge", CloudProvider.AWS, InstanceType.GPU, 8, 61.0, 1, "V100", 3.06, 10.0),
            InstanceConfig("p3.8xlarge", CloudProvider.AWS, InstanceType.GPU, 32, 244.0, 4, "V100", 12.24, 40.0),
            InstanceConfig("g4dn.xlarge", CloudProvider.AWS, InstanceType.GPU, 4, 16.0, 1, "T4", 0.526, 2.0),
            InstanceConfig("g4dn.2xlarge", CloudProvider.AWS, InstanceType.GPU, 8, 32.0, 1, "T4", 0.752, 3.0),
            
            # AWS CPU实例
            InstanceConfig("m5.large", CloudProvider.AWS, InstanceType.INTEL, 2, 8.0, baseline_price=0.096, max_spot_price=0.5),
            InstanceConfig("m5.xlarge", CloudProvider.AWS, InstanceType.INTEL, 4, 16.0, baseline_price=0.192, max_spot_price=1.0),
            InstanceConfig("m5.2xlarge", CloudProvider.AWS, InstanceType.INTEL, 8, 32.0, baseline_price=0.384, max_spot_price=2.0),
            InstanceConfig("m6g.large", CloudProvider.AWS, InstanceType.ARM, 2, 8.0, baseline_price=0.077, max_spot_price=0.4),
            InstanceConfig("m6a.large", CloudProvider.AWS, InstanceType.AMD, 2, 8.0, baseline_price=0.0864, max_spot_price=0.45),
            InstanceConfig("c5.large", CloudProvider.AWS, InstanceType.INTEL, 2, 4.0, baseline_price=0.085, max_spot_price=0.4),
            InstanceConfig("c5.xlarge", CloudProvider.AWS, InstanceType.INTEL, 4, 8.0, baseline_price=0.17, max_spot_price=0.8),
            InstanceConfig("r5.large", CloudProvider.AWS, InstanceType.INTEL, 2, 16.0, baseline_price=0.126, max_spot_price=0.6),
            
            # Azure实例
            InstanceConfig("Standard_NC6", CloudProvider.AZURE, InstanceType.GPU, 6, 56.0, 1, "K80", 0.90, 3.0),
            InstanceConfig("Standard_NC24", CloudProvider.AZURE, InstanceType.GPU, 24, 224.0, 4, "K80", 3.60, 12.0),
            InstanceConfig("Standard_NV6", CloudProvider.AZURE, InstanceType.GPU, 6, 56.0, 1, "M60", 1.08, 4.0),
            InstanceConfig("Standard_D2s_v3", CloudProvider.AZURE, InstanceType.INTEL, 2, 8.0, baseline_price=0.096, max_spot_price=0.5),
            InstanceConfig("Standard_D4s_v3", CloudProvider.AZURE, InstanceType.INTEL, 4, 16.0, baseline_price=0.192, max_spot_price=1.0),
            InstanceConfig("Standard_B2s", CloudProvider.AZURE, InstanceType.INTEL, 2, 4.0, baseline_price=0.0416, max_spot_price=0.2),
            
            # GCP实例
            InstanceConfig("n1-standard-2", CloudProvider.GCP, InstanceType.INTEL, 2, 7.5, baseline_price=0.095, max_spot_price=0.5),
            InstanceConfig("n1-standard-4", CloudProvider.GCP, InstanceType.INTEL, 4, 15.0, baseline_price=0.19, max_spot_price=1.0),
            InstanceConfig("n1-standard-8", CloudProvider.GCP, InstanceType.INTEL, 8, 30.0, baseline_price=0.38, max_spot_price=2.0),
            InstanceConfig("n1-highmem-2", CloudProvider.GCP, InstanceType.INTEL, 2, 13.0, baseline_price=0.118, max_spot_price=0.6),
            InstanceConfig("n1-highcpu-4", CloudProvider.GCP, InstanceType.INTEL, 4, 3.6, baseline_price=0.071, max_spot_price=0.4),
            InstanceConfig("a2-highgpu-1g", CloudProvider.GCP, InstanceType.GPU, 12, 85.0, 1, "A100", 2.939, 10.0),

            # 阿里云ECS实例
            InstanceConfig("ecs.c7.large", CloudProvider.ALIBABA, InstanceType.INTEL, 2, 4.0, baseline_price=0.35, max_spot_price=0.2),
            InstanceConfig("ecs.g7.large", CloudProvider.ALIBABA, InstanceType.INTEL, 2, 8.0, baseline_price=0.45, max_spot_price=0.25),
            InstanceConfig("ecs.r7.large", CloudProvider.ALIBABA, InstanceType.INTEL, 2, 16.0, baseline_price=0.55, max_spot_price=0.3),
            InstanceConfig("ecs.c7.xlarge", CloudProvider.ALIBABA, InstanceType.INTEL, 4, 8.0, baseline_price=0.70, max_spot_price=0.4),
            InstanceConfig("ecs.g7.xlarge", CloudProvider.ALIBABA, InstanceType.INTEL, 4, 16.0, baseline_price=0.90, max_spot_price=0.5),
            InstanceConfig("ecs.r7.xlarge", CloudProvider.ALIBABA, InstanceType.INTEL, 4, 32.0, baseline_price=1.10, max_spot_price=0.6),
            InstanceConfig("ecs.c8y.large", CloudProvider.ALIBABA, InstanceType.ARM, 2, 4.0, baseline_price=0.28, max_spot_price=0.15),
            InstanceConfig("ecs.g8y.large", CloudProvider.ALIBABA, InstanceType.ARM, 2, 8.0, baseline_price=0.36, max_spot_price=0.2),
        ]
        self.config.instances = default_instances
    
    def load_from_yaml(self, config_path: str) -> None:
        """
        从YAML文件加载配置
        
        Args:
            config_path: YAML配置文件路径
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                yaml_config = yaml.safe_load(f)
            
            if yaml_config:
                self._update_config_from_dict(yaml_config)
                logger.info(f"配置已从 {config_path} 加载")
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            raise
    
    def _update_config_from_dict(self, config_dict: Dict[str, Any]) -> None:
        """从字典更新配置"""
        # 更新基础配置
        if 'project_name' in config_dict:
            self.config.project_name = config_dict['project_name']
        if 'version' in config_dict:
            self.config.version = config_dict['version']
        if 'debug' in config_dict:
            self.config.debug = config_dict['debug']
        
        # 更新数据库配置
        if 'database' in config_dict:
            db_dict = config_dict['database']
            for key, value in db_dict.items():
                if key == 'timescale' and isinstance(value, dict):
                    # 特殊处理TimescaleDB嵌套配置
                    for ts_key, ts_value in value.items():
                        if hasattr(self.config.database.timescale, ts_key):
                            setattr(self.config.database.timescale, ts_key, ts_value)
                elif hasattr(self.config.database, key):
                    setattr(self.config.database, key, value)
        
        # 更新日志配置
        if 'logging' in config_dict:
            log_dict = config_dict['logging']
            for key, value in log_dict.items():
                if hasattr(self.config.logging, key):
                    setattr(self.config.logging, key, value)
        
        # 更新AWS配置
        if 'aws' in config_dict:
            aws_dict = config_dict['aws']
            for key, value in aws_dict.items():
                if hasattr(self.config.aws, key):
                    setattr(self.config.aws, key, value)
        
        # 更新Azure配置
        if 'azure' in config_dict:
            azure_dict = config_dict['azure']
            for key, value in azure_dict.items():
                if hasattr(self.config.azure, key):
                    setattr(self.config.azure, key, value)
        
        # 更新GCP配置
        if 'gcp' in config_dict:
            gcp_dict = config_dict['gcp']
            for key, value in gcp_dict.items():
                if hasattr(self.config.gcp, key):
                    setattr(self.config.gcp, key, value)
        
        # 更新阿里云配置
        if 'alibaba' in config_dict:
            alibaba_dict = config_dict['alibaba']
            for key, value in alibaba_dict.items():
                if hasattr(self.config.alibaba, key):
                    setattr(self.config.alibaba, key, value)
        
        # 更新策略配置
        if 'strategy' in config_dict:
            strategy_dict = config_dict['strategy']
            for key, value in strategy_dict.items():
                if key in ['price_prediction', 'interruption', 'scheduler', 'risk_manager', 'executor']:
                    continue
                if hasattr(self.config.strategy, key):
                    setattr(self.config.strategy, key, value)
            
            # 更新子配置
            if 'price_prediction' in strategy_dict:
                for key, value in strategy_dict['price_prediction'].items():
                    if hasattr(self.config.strategy.price_prediction, key):
                        setattr(self.config.strategy.price_prediction, key, value)
            
            if 'interruption' in strategy_dict:
                for key, value in strategy_dict['interruption'].items():
                    if hasattr(self.config.strategy.interruption, key):
                        setattr(self.config.strategy.interruption, key, value)
            
            if 'scheduler' in strategy_dict:
                for key, value in strategy_dict['scheduler'].items():
                    if hasattr(self.config.strategy.scheduler, key):
                        setattr(self.config.strategy.scheduler, key, value)
            
            if 'risk_manager' in strategy_dict:
                for key, value in strategy_dict['risk_manager'].items():
                    if hasattr(self.config.strategy.risk_manager, key):
                        setattr(self.config.strategy.risk_manager, key, value)
            
            if 'executor' in strategy_dict:
                for key, value in strategy_dict['executor'].items():
                    if hasattr(self.config.strategy.executor, key):
                        setattr(self.config.strategy.executor, key, value)
        
        # 更新可视化配置
        if 'visualization' in config_dict:
            viz_dict = config_dict['visualization']
            for key, value in viz_dict.items():
                if hasattr(self.config.visualization, key):
                    setattr(self.config.visualization, key, value)
        
        # 更新仪表板配置
        if 'dashboard' in config_dict:
            dash_dict = config_dict['dashboard']
            for key, value in dash_dict.items():
                if hasattr(self.config.dashboard, key):
                    setattr(self.config.dashboard, key, value)
        
        # 更新回测配置
        if 'backtest' in config_dict:
            backtest_dict = config_dict['backtest']
            for key, value in backtest_dict.items():
                if hasattr(self.config.backtest, key):
                    setattr(self.config.backtest, key, value)
    
    def _apply_env_overrides(self) -> None:
        """应用环境变量覆盖"""
        # AWS凭证
        if os.getenv('AWS_ACCESS_KEY_ID'):
            self.config.aws.access_key_id = os.getenv('AWS_ACCESS_KEY_ID')
        if os.getenv('AWS_SECRET_ACCESS_KEY'):
            self.config.aws.secret_access_key = os.getenv('AWS_SECRET_ACCESS_KEY')
        if os.getenv('AWS_DEFAULT_REGION'):
            self.config.aws.region = os.getenv('AWS_DEFAULT_REGION')
        
        # Azure凭证
        if os.getenv('AZURE_SUBSCRIPTION_ID'):
            self.config.azure.subscription_id = os.getenv('AZURE_SUBSCRIPTION_ID')
        if os.getenv('AZURE_TENANT_ID'):
            self.config.azure.tenant_id = os.getenv('AZURE_TENANT_ID')
        if os.getenv('AZURE_CLIENT_ID'):
            self.config.azure.client_id = os.getenv('AZURE_CLIENT_ID')
        if os.getenv('AZURE_CLIENT_SECRET'):
            self.config.azure.client_secret = os.getenv('AZURE_CLIENT_SECRET')
        
        # GCP凭证
        if os.getenv('GCP_PROJECT_ID'):
            self.config.gcp.project_id = os.getenv('GCP_PROJECT_ID')
        if os.getenv('GOOGLE_APPLICATION_CREDENTIALS'):
            self.config.gcp.credentials_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
        
        # 阿里云凭证
        if os.getenv('ALIBABA_ACCESS_KEY_ID'):
            self.config.alibaba.access_key_id = os.getenv('ALIBABA_ACCESS_KEY_ID')
        if os.getenv('ALIBABA_ACCESS_KEY_SECRET'):
            self.config.alibaba.access_key_secret = os.getenv('ALIBABA_ACCESS_KEY_SECRET')
        if os.getenv('ALIBABA_DEFAULT_REGION'):
            self.config.alibaba.region_id = os.getenv('ALIBABA_DEFAULT_REGION')
        
        # 调试模式
        if os.getenv('DEBUG'):
            self.config.debug = os.getenv('DEBUG', 'false').lower() == 'true'
        
        # 执行模式
        if os.getenv('EXECUTOR_MODE'):
            self.config.strategy.executor.mode = os.getenv('EXECUTOR_MODE')
    
    def _setup_logging(self) -> None:
        """设置日志"""
        # 确保日志目录存在
        log_dir = Path(self.config.logging.file_path).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # 配置loguru
        logger.remove()
        
        # 添加文件处理器
        logger.add(
            self.config.logging.file_path,
            level=self.config.logging.level,
            format=self.config.logging.format,
            rotation=self.config.logging.rotation,
            retention=self.config.logging.retention,
            encoding='utf-8'
        )
        
        # 添加控制台处理器
        if self.config.logging.console_output:
            logger.add(
                lambda msg: print(msg, end=''),
                level=self.config.logging.level,
                format=self.config.logging.format,
                colorize=True
            )
    
    def get_config(self) -> AppConfig:
        """获取当前配置"""
        return self.config
    
    def save_to_yaml(self, config_path: str) -> None:
        """
        保存配置到YAML文件
        
        Args:
            config_path: 目标YAML文件路径
        """
        try:
            config_dict = asdict(self.config)
            
            # 处理Path对象
            def convert_paths(obj):
                if isinstance(obj, Path):
                    return str(obj)
                elif isinstance(obj, dict):
                    return {k: convert_paths(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_paths(item) for item in obj]
                elif isinstance(obj, Enum):
                    return obj.value
                return obj
            
            config_dict = convert_paths(config_dict)
            
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
            
            logger.info(f"配置已保存到 {config_path}")
        except Exception as e:
            logger.error(f"保存配置文件失败: {e}")
            raise
    
    def get_instances_by_provider(self, provider: CloudProvider) -> List[InstanceConfig]:
        """
        获取指定云服务商的实例列表
        
        Args:
            provider: 云服务商
            
        Returns:
            实例配置列表
        """
        return [inst for inst in self.config.instances if inst.provider == provider]
    
    def get_instances_by_type(self, instance_type: InstanceType) -> List[InstanceConfig]:
        """
        获取指定类型的实例列表
        
        Args:
            instance_type: 实例类型
            
        Returns:
            实例配置列表
        """
        return [inst for inst in self.config.instances if inst.instance_type == instance_type]
    
    def get_instance_by_name(self, name: str) -> Optional[InstanceConfig]:
        """
        根据名称获取实例配置
        
        Args:
            name: 实例名称
            
        Returns:
            实例配置，如果不存在则返回None
        """
        for inst in self.config.instances:
            if inst.name == name:
                return inst
        return None


# 全局配置管理器实例
_config_manager: Optional[ConfigManager] = None


def get_config_manager(config_path: Optional[str] = None) -> ConfigManager:
    """
    获取全局配置管理器实例（单例模式）
    
    Args:
        config_path: YAML配置文件路径
        
    Returns:
        配置管理器实例
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_path)
    return _config_manager


def reset_config_manager() -> None:
    """重置全局配置管理器实例"""
    global _config_manager
    _config_manager = None


if __name__ == "__main__":
    # 测试配置模块
    config_manager = ConfigManager()
    config = config_manager.get_config()
    
    print(f"项目名称: {config.project_name}")
    print(f"版本: {config.version}")
    print(f"实例数量: {len(config.instances)}")
    print(f"AWS实例: {len(config_manager.get_instances_by_provider(CloudProvider.AWS))}")
    print(f"GPU实例: {len(config_manager.get_instances_by_type(InstanceType.GPU))}")
    print(f"阿里云实例: {len(config_manager.get_instances_by_provider(CloudProvider.ALIBABA))}")
    
    # 保存默认配置
    config_manager.save_to_yaml("config/default_config.yaml")
    print("默认配置已保存到 config/default_config.yaml")
