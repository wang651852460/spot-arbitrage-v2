"""
数据采集模块 - 增强版Spot实例套利量化模型

提供多数据源采集能力，包括：
- 模拟数据生成（用于回测和测试）
- 真实云API接口（AWS boto3, Azure SDK, GCP SDK）
- 数据缓存机制（SQLite）
- 数据质量检查
"""

import sqlite3
import json
import hashlib
import asyncio
import aiohttp
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger

# 尝试导入云SDK
try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False
    logger.warning("boto3未安装，AWS API功能不可用")

try:
    from azure.identity import DefaultAzureCredential
    from azure.mgmt.compute import ComputeManagementClient
    AZURE_AVAILABLE = True
except ImportError:
    AZURE_AVAILABLE = False
    logger.warning("azure-mgmt-compute未安装，Azure API功能不可用")

try:
    from google.cloud import compute_v1
    from google.oauth2 import service_account
    GCP_AVAILABLE = True
except ImportError:
    GCP_AVAILABLE = False
    logger.warning("google-cloud-compute未安装，GCP API功能不可用")

# 尝试导入阿里云SDK
try:
    from alibabacloud_ecs20140526.client import Client as EcsClient
    from alibabacloud_tea_openapi import models as open_api_models
    ALIBABA_AVAILABLE = True
except ImportError:
    ALIBABA_AVAILABLE = False
    logger.warning("alibabacloud-ecs-sdk未安装，阿里云API功能不可用")

from config import (
    ConfigManager, CloudProvider, InstanceConfig, 
    get_config_manager, AppConfig
)


@dataclass
class SpotPriceData:
    """Spot价格数据"""
    timestamp: datetime
    provider: CloudProvider
    region: str
    instance_type: str
    spot_price: float
    on_demand_price: float
    availability_zone: Optional[str] = None
    savings_percent: float = 0.0
    
    def __post_init__(self):
        """计算节省百分比"""
        if self.on_demand_price > 0:
            self.savings_percent = (1 - self.spot_price / self.on_demand_price) * 100


@dataclass
class InterruptionEvent:
    """中断事件数据"""
    timestamp: datetime
    provider: CloudProvider
    region: str
    instance_type: str
    instance_id: Optional[str] = None
    interruption_type: str = "capacity"  # capacity, price, user
    duration_minutes: Optional[float] = None
    recovery_time: Optional[datetime] = None


@dataclass
class DataQualityReport:
    """数据质量报告"""
    total_records: int
    missing_values: Dict[str, int]
    outliers: Dict[str, int]
    duplicates: int
    timestamp_range: Tuple[datetime, datetime]
    completeness_score: float
    accuracy_score: float
    freshness_score: float
    overall_score: float


class DataCache:
    """
    数据缓存管理器
    
    使用SQLite实现数据缓存，支持TTL（生存时间）机制。
    """
    
    def __init__(self, db_path: str = "data/cache.db", ttl_hours: int = 1):
        """
        初始化缓存管理器
        
        Args:
            db_path: 数据库文件路径
            ttl_hours: 缓存生存时间（小时）
        """
        self.db_path = db_path
        self.ttl = timedelta(hours=ttl_hours)
        self._init_db()
    
    def _init_db(self) -> None:
        """初始化数据库表"""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Spot价格缓存表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS spot_price_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cache_key TEXT UNIQUE,
                    provider TEXT,
                    region TEXT,
                    instance_type TEXT,
                    data TEXT,
                    created_at TIMESTAMP,
                    expires_at TIMESTAMP
                )
            ''')
            
            # 中断事件缓存表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS interruption_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cache_key TEXT UNIQUE,
                    provider TEXT,
                    region TEXT,
                    instance_type TEXT,
                    data TEXT,
                    created_at TIMESTAMP,
                    expires_at TIMESTAMP
                )
            ''')
            
            # 创建索引
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_spot_price_expires 
                ON spot_price_cache(expires_at)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_interruption_expires 
                ON interruption_cache(expires_at)
            ''')
            
            conn.commit()
        
        logger.info(f"数据缓存已初始化: {self.db_path}")
    
    def _generate_key(self, provider: str, region: str, instance_type: str, 
                      start_time: datetime, end_time: datetime) -> str:
        """生成缓存键"""
        key_str = f"{provider}:{region}:{instance_type}:{start_time.isoformat()}:{end_time.isoformat()}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get_spot_prices(self, provider: str, region: str, instance_type: str,
                       start_time: datetime, end_time: datetime) -> Optional[List[SpotPriceData]]:
        """
        从缓存获取Spot价格数据
        
        Args:
            provider: 云服务商
            region: 区域
            instance_type: 实例类型
            start_time: 开始时间
            end_time: 结束时间
            
        Returns:
            Spot价格数据列表，如果缓存未命中则返回None
        """
        cache_key = self._generate_key(provider, region, instance_type, start_time, end_time)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT data FROM spot_price_cache 
                WHERE cache_key = ? AND expires_at > ?
            ''', (cache_key, datetime.now()))
            
            row = cursor.fetchone()
            if row:
                data = json.loads(row[0])
                prices = []
                for item in data:
                    item['timestamp'] = datetime.fromisoformat(item['timestamp'])
                    item['provider'] = CloudProvider(item['provider'])
                    prices.append(SpotPriceData(**item))
                logger.debug(f"缓存命中: {cache_key}")
                return prices
        
        return None
    
    def set_spot_prices(self, provider: str, region: str, instance_type: str,
                       start_time: datetime, end_time: datetime, 
                       data: List[SpotPriceData]) -> None:
        """
        缓存Spot价格数据
        
        Args:
            provider: 云服务商
            region: 区域
            instance_type: 实例类型
            start_time: 开始时间
            end_time: 结束时间
            data: Spot价格数据列表
        """
        cache_key = self._generate_key(provider, region, instance_type, start_time, end_time)
        expires_at = datetime.now() + self.ttl
        
        # 序列化数据
        serialized_data = []
        for item in data:
            item_dict = asdict(item)
            item_dict['timestamp'] = item.timestamp.isoformat()
            item_dict['provider'] = item.provider.value
            serialized_data.append(item_dict)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO spot_price_cache 
                (cache_key, provider, region, instance_type, data, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (cache_key, provider, region, instance_type, 
                  json.dumps(serialized_data), datetime.now(), expires_at))
            conn.commit()
        
        logger.debug(f"数据已缓存: {cache_key}")
    
    def clear_expired(self) -> int:
        """
        清理过期缓存
        
        Returns:
            清理的记录数
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('DELETE FROM spot_price_cache WHERE expires_at <= ?', (datetime.now(),))
            spot_deleted = cursor.rowcount
            
            cursor.execute('DELETE FROM interruption_cache WHERE expires_at <= ?', (datetime.now(),))
            interruption_deleted = cursor.rowcount
            
            conn.commit()
        
        total = spot_deleted + interruption_deleted
        if total > 0:
            logger.info(f"已清理 {total} 条过期缓存记录")
        return total


class BaseDataSource(ABC):
    """数据源基类"""
    
    def __init__(self, provider: CloudProvider, config: Any):
        self.provider = provider
        self.config = config
    
    @abstractmethod
    def fetch_spot_prices(self, region: str, instance_type: str,
                         start_time: datetime, end_time: datetime) -> List[SpotPriceData]:
        """获取Spot价格数据"""
        pass
    
    @abstractmethod
    def fetch_interruption_history(self, region: str, instance_type: str,
                                   start_time: datetime, end_time: datetime) -> List[InterruptionEvent]:
        """获取中断历史数据"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """检查数据源是否可用"""
        pass


class SimulatedDataSource(BaseDataSource):
    """
    模拟数据源
    
    用于回测和测试，生成模拟的Spot价格和中断事件数据。
    """
    
    def __init__(self, provider: CloudProvider, config: Any, 
                 random_seed: Optional[int] = None):
        super().__init__(provider, config)
        self.rng = np.random.RandomState(random_seed)
        
        # 价格参数配置
        self.price_params = {
            CloudProvider.AWS: {'mean_discount': 0.6, 'volatility': 0.15, 'trend': -0.001},
            CloudProvider.AZURE: {'mean_discount': 0.55, 'volatility': 0.12, 'trend': -0.0005},
            CloudProvider.GCP: {'mean_discount': 0.65, 'volatility': 0.18, 'trend': -0.0015},
            CloudProvider.ALIBABA: {'mean_discount': 0.25, 'volatility': 0.13, 'trend': -0.0008},
        }
        
        # 中断率配置（每小时）
        self.interruption_rates = {
            CloudProvider.AWS: 0.02,
            CloudProvider.AZURE: 0.015,
            CloudProvider.GCP: 0.025,
            CloudProvider.ALIBABA: 0.018,
        }
    
    def is_available(self) -> bool:
        """模拟数据源始终可用"""
        return True
    
    def fetch_spot_prices(self, region: str, instance_type: str,
                         start_time: datetime, end_time: datetime) -> List[SpotPriceData]:
        """
        生成模拟Spot价格数据
        
        使用几何布朗运动模型模拟价格波动。
        """
        params = self.price_params.get(self.provider, self.price_params[CloudProvider.AWS])
        
        # 获取基准价格
        base_price = 1.0
        if hasattr(self.config, 'instances'):
            for inst in self.config.instances:
                if inst.name == instance_type:
                    base_price = inst.baseline_price
                    break
        
        # 生成时间序列
        hours = int((end_time - start_time).total_seconds() / 3600) + 1
        timestamps = [start_time + timedelta(hours=i) for i in range(hours)]
        
        # 使用几何布朗运动生成价格
        dt = 1.0  # 1小时
        prices = []
        current_price = base_price * (1 - params['mean_discount'])
        
        for i, ts in enumerate(timestamps):
            # 添加日周期波动
            hour_of_day = ts.hour
            daily_factor = 1 + 0.1 * np.sin(2 * np.pi * hour_of_day / 24 - np.pi/2)
            
            # 添加周周期波动
            day_of_week = ts.weekday()
            weekly_factor = 1 + 0.05 * np.sin(2 * np.pi * day_of_week / 7)
            
            # 随机波动
            dW = self.rng.normal(0, np.sqrt(dt))
            price_change = params['trend'] * current_price * dt + \
                          params['volatility'] * current_price * dW
            
            current_price = max(0.01, current_price + price_change)
            spot_price = current_price * daily_factor * weekly_factor
            
            prices.append(SpotPriceData(
                timestamp=ts,
                provider=self.provider,
                region=region,
                instance_type=instance_type,
                spot_price=round(spot_price, 4),
                on_demand_price=round(base_price, 4),
                availability_zone=f"{region}a" if i % 3 == 0 else (f"{region}b" if i % 3 == 1 else f"{region}c")
            ))
        
        return prices
    
    def fetch_interruption_history(self, region: str, instance_type: str,
                                   start_time: datetime, end_time: datetime) -> List[InterruptionEvent]:
        """
        生成模拟中断事件数据
        """
        rate = self.interruption_rates.get(self.provider, 0.02)
        hours = int((end_time - start_time).total_seconds() / 3600)
        
        # 根据泊松分布生成中断事件数
        expected_events = rate * hours
        num_events = self.rng.poisson(expected_events)
        
        events = []
        for _ in range(num_events):
            # 随机生成中断时间
            random_hours = self.rng.uniform(0, hours)
            event_time = start_time + timedelta(hours=random_hours)
            
            # 中断持续时间（分钟）
            duration = self.rng.exponential(30)  # 平均30分钟
            
            events.append(InterruptionEvent(
                timestamp=event_time,
                provider=self.provider,
                region=region,
                instance_type=instance_type,
                instance_id=f"sim-{self.rng.randint(10000, 99999)}",
                interruption_type=self.rng.choice(['capacity', 'price', 'user'], p=[0.7, 0.2, 0.1]),
                duration_minutes=round(duration, 2),
                recovery_time=event_time + timedelta(minutes=duration)
            ))
        
        return sorted(events, key=lambda x: x.timestamp)


class AWSDataSource(BaseDataSource):
    """AWS数据源"""
    
    def __init__(self, config: Any):
        super().__init__(CloudProvider.AWS, config)
        self.client = None
        self._init_client()
    
    def _init_client(self) -> None:
        """初始化AWS客户端"""
        if not BOTO3_AVAILABLE:
            return
        
        try:
            session_kwargs = {'region_name': self.config.region}
            
            if self.config.access_key_id and self.config.secret_access_key:
                session_kwargs['aws_access_key_id'] = self.config.access_key_id
                session_kwargs['aws_secret_access_key'] = self.config.secret_access_key
            
            session = boto3.Session(**session_kwargs)
            self.client = session.client('ec2')
            logger.info("AWS客户端初始化成功")
        except Exception as e:
            logger.error(f"AWS客户端初始化失败: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """检查AWS客户端是否可用"""
        return BOTO3_AVAILABLE and self.client is not None
    
    def fetch_spot_prices(self, region: str, instance_type: str,
                         start_time: datetime, end_time: datetime) -> List[SpotPriceData]:
        """
        从AWS获取Spot价格历史
        
        注意：需要有效的AWS凭证
        """
        if not self.is_available():
            logger.warning("AWS客户端不可用，返回空列表")
            return []
        
        try:
            # 获取Spot价格历史
            response = self.client.describe_spot_price_history(
                InstanceTypes=[instance_type],
                StartTime=start_time,
                EndTime=end_time,
                ProductDescriptions=['Linux/UNIX']
            )
            
            prices = []
            for item in response.get('SpotPriceHistory', []):
                # 获取按需价格（简化处理，实际需要调用其他API）
                on_demand_price = 1.0  # 占位符
                
                prices.append(SpotPriceData(
                    timestamp=item['Timestamp'],
                    provider=CloudProvider.AWS,
                    region=item['AvailabilityZone'][:-1],  # 去掉末尾字母
                    instance_type=item['InstanceType'],
                    spot_price=float(item['SpotPrice']),
                    on_demand_price=on_demand_price,
                    availability_zone=item['AvailabilityZone']
                ))
            
            return prices
        
        except ClientError as e:
            logger.error(f"AWS API调用失败: {e}")
            return []
        except Exception as e:
            logger.error(f"获取AWS Spot价格失败: {e}")
            return []
    
    def fetch_interruption_history(self, region: str, instance_type: str,
                                   start_time: datetime, end_time: datetime) -> List[InterruptionEvent]:
        """
        AWS不提供直接的中断历史API，需要通过CloudTrail等间接获取
        这里返回空列表
        """
        logger.warning("AWS中断历史API不可用，返回空列表")
        return []


class AzureDataSource(BaseDataSource):
    """Azure数据源"""
    
    def __init__(self, config: Any):
        super().__init__(CloudProvider.AZURE, config)
        self.client = None
        self._init_client()
    
    def _init_client(self) -> None:
        """初始化Azure客户端"""
        if not AZURE_AVAILABLE:
            return
        
        try:
            credential = DefaultAzureCredential()
            self.client = ComputeManagementClient(credential, self.config.subscription_id)
            logger.info("Azure客户端初始化成功")
        except Exception as e:
            logger.error(f"Azure客户端初始化失败: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """检查Azure客户端是否可用"""
        return AZURE_AVAILABLE and self.client is not None
    
    def fetch_spot_prices(self, region: str, instance_type: str,
                         start_time: datetime, end_time: datetime) -> List[SpotPriceData]:
        """
        从Azure获取Spot价格
        
        注意：Azure Spot VM API与AWS不同
        """
        if not self.is_available():
            logger.warning("Azure客户端不可用，返回空列表")
            return []
        
        try:
            # Azure的Spot价格获取逻辑
            # 注意：Azure没有直接的历史价格API，需要自定义实现
            logger.warning("Azure Spot价格历史API需要自定义实现")
            return []
        
        except Exception as e:
            logger.error(f"获取Azure Spot价格失败: {e}")
            return []
    
    def fetch_interruption_history(self, region: str, instance_type: str,
                                   start_time: datetime, end_time: datetime) -> List[InterruptionEvent]:
        """Azure中断历史API"""
        logger.warning("Azure中断历史API不可用，返回空列表")
        return []


class GCPDataSource(BaseDataSource):
    """GCP数据源"""
    
    def __init__(self, config: Any):
        super().__init__(CloudProvider.GCP, config)
        self.client = None
        self._init_client()
    
    def _init_client(self) -> None:
        """初始化GCP客户端"""
        if not GCP_AVAILABLE:
            return
        
        try:
            if self.config.credentials_path:
                credentials = service_account.Credentials.from_service_account_file(
                    self.config.credentials_path
                )
                self.client = compute_v1.InstancesClient(credentials=credentials)
            else:
                self.client = compute_v1.InstancesClient()
            
            logger.info("GCP客户端初始化成功")
        except Exception as e:
            logger.error(f"GCP客户端初始化失败: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """检查GCP客户端是否可用"""
        return GCP_AVAILABLE and self.client is not None
    
    def fetch_spot_prices(self, region: str, instance_type: str,
                         start_time: datetime, end_time: datetime) -> List[SpotPriceData]:
        """
        从GCP获取Spot价格
        
        注意：GCP的Spot价格机制与AWS不同
        """
        if not self.is_available():
            logger.warning("GCP客户端不可用，返回空列表")
            return []
        
        try:
            # GCP Spot价格获取逻辑
            logger.warning("GCP Spot价格历史API需要自定义实现")
            return []
        
        except Exception as e:
            logger.error(f"获取GCP Spot价格失败: {e}")
            return []
    
    def fetch_interruption_history(self, region: str, instance_type: str,
                                   start_time: datetime, end_time: datetime) -> List[InterruptionEvent]:
        """GCP中断历史API"""
        logger.warning("GCP中断历史API不可用，返回空列表")
        return []


class AlibabaCloudDataSource(BaseDataSource):
    """
    阿里云数据源
    
    通过阿里云ECS API获取Spot价格和中断数据。
    API: DescribeSpotPriceHistory, DescribeSpotAdvice, DescribePrice
    """
    
    def __init__(self, config: Any):
        super().__init__(CloudProvider.ALIBABA, config)
        self.client = None
        self._init_client()
    
    def _init_client(self) -> None:
        """初始化阿里云ECS客户端"""
        if not ALIBABA_AVAILABLE:
            return
        
        try:
            config = open_api_models.Config(
                access_key_id=self.config.access_key_id,
                access_key_secret=self.config.access_key_secret,
                region_id=self.config.region_id
            )
            self.client = EcsClient(config)
            logger.info("阿里云ECS客户端初始化成功")
        except Exception as e:
            logger.error(f"阿里云ECS客户端初始化失败: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """检查阿里云客户端是否可用"""
        return ALIBABA_AVAILABLE and self.client is not None
    
    def fetch_spot_prices(self, region: str, instance_type: str,
                         start_time: datetime, end_time: datetime) -> List[SpotPriceData]:
        """
        从阿里云获取Spot价格历史
        
        使用DescribeSpotPriceHistory API
        """
        if not self.is_available():
            logger.warning("阿里云客户端不可用，返回空列表")
            return []
        
        try:
            # 调用DescribeSpotPriceHistory API
            from alibabacloud_ecs20140526 import models as ecs_models
            
            # 阿里云要求 end_time 必须小于当前时间（UTC），提前5分钟确保合规
            from datetime import timezone
            now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
            effective_end_time = end_time if end_time < now_utc - timedelta(minutes=5) else now_utc - timedelta(minutes=5)
            # 确保 start_time < end_time
            effective_start_time = start_time if start_time < effective_end_time else effective_end_time - timedelta(hours=1)
            
            request = ecs_models.DescribeSpotPriceHistoryRequest(
                region_id=region,
                instance_type=instance_type,
                network_type="vpc",
                start_time=effective_start_time.strftime('%Y-%m-%dT%H:%M:%SZ'),
                end_time=effective_end_time.strftime('%Y-%m-%dT%H:%M:%SZ')
            )
            
            response = self.client.describe_spot_price_history(request)
            
            prices = []
            currency = self.config.currency
            
            # 兼容不同版本的SDK响应格式
            spot_prices = []
            if hasattr(response.body, 'spot_price_historys') and response.body.spot_price_historys:
                spot_prices = response.body.spot_price_historys
            elif hasattr(response.body, 'spot_prices') and response.body.spot_prices:
                # 新SDK版本: body.spot_prices.spot_price_type 是列表
                sp = response.body.spot_prices
                if hasattr(sp, 'spot_price_type') and sp.spot_price_type:
                    spot_prices = sp.spot_price_type
                elif hasattr(sp, '__iter__'):
                    spot_prices = sp
            
            for item in spot_prices:
                # 阿里云价格单位为元/小时，转换为统一格式
                spot_price = float(item.spot_price)
                on_demand_price = spot_price / (1 - 0.25)  # 估算按需价格
                
                prices.append(SpotPriceData(
                    timestamp=datetime.strptime(item.timestamp, '%Y-%m-%dT%H:%M:%SZ')
                                   if hasattr(item, 'timestamp') else datetime.now(),
                    provider=CloudProvider.ALIBABA,
                    region=region,
                    instance_type=instance_type,
                    spot_price=spot_price,
                    on_demand_price=on_demand_price,
                    availability_zone=item.zone_id if hasattr(item, 'zone_id') else None
                ))
            
            return prices
        
        except Exception as e:
            logger.error(f"获取阿里云Spot价格失败: {e}")
            return []
    
    def fetch_interruption_history(self, region: str, instance_type: str,
                                   start_time: datetime, end_time: datetime) -> List[InterruptionEvent]:
        """
        阿里云中断历史数据
        
        阿里云不提供直接的中断历史API，需要通过操作审计等间接获取。
        返回空列表。
        """
        logger.warning("阿里云中断历史API不可用，返回空列表")
        return []


class DataQualityChecker:
    """
    数据质量检查器
    
    检查数据的完整性、准确性和时效性。
    """
    
    def __init__(self):
        self.completeness_threshold = 0.95
        self.accuracy_threshold = 0.90
        self.freshness_threshold_hours = 2
    
    def check_spot_prices(self, data: List[SpotPriceData]) -> DataQualityReport:
        """
        检查Spot价格数据质量
        
        Args:
            data: Spot价格数据列表
            
        Returns:
            数据质量报告
        """
        if not data:
            return DataQualityReport(
                total_records=0,
                missing_values={},
                outliers={},
                duplicates=0,
                timestamp_range=(datetime.now(), datetime.now()),
                completeness_score=0.0,
                accuracy_score=0.0,
                freshness_score=0.0,
                overall_score=0.0
            )
        
        total = len(data)
        
        # 检查缺失值
        missing_values = {
            'spot_price': sum(1 for d in data if d.spot_price is None or d.spot_price <= 0),
            'on_demand_price': sum(1 for d in data if d.on_demand_price is None or d.on_demand_price <= 0),
            'timestamp': sum(1 for d in data if d.timestamp is None),
        }
        
        # 检查异常值（使用IQR方法）
        spot_prices = [d.spot_price for d in data if d.spot_price is not None]
        if spot_prices:
            q1, q3 = np.percentile(spot_prices, [25, 75])
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = {
                'spot_price': sum(1 for p in spot_prices if p < lower_bound or p > upper_bound)
            }
        else:
            outliers = {'spot_price': 0}
        
        # 检查重复
        seen = set()
        duplicates = 0
        for d in data:
            key = (d.timestamp, d.provider, d.region, d.instance_type)
            if key in seen:
                duplicates += 1
            seen.add(key)
        
        # 时间范围
        timestamps = [d.timestamp for d in data if d.timestamp]
        timestamp_range = (min(timestamps), max(timestamps)) if timestamps else (datetime.now(), datetime.now())
        
        # 计算分数
        total_missing = sum(missing_values.values())
        completeness_score = max(0, 1 - total_missing / (total * len(missing_values)))
        accuracy_score = max(0, 1 - sum(outliers.values()) / total)
        
        # 时效性分数
        latest_timestamp = timestamp_range[1]
        hours_since_latest = (datetime.now() - latest_timestamp).total_seconds() / 3600
        freshness_score = max(0, 1 - hours_since_latest / self.freshness_threshold_hours)
        
        # 综合分数
        overall_score = (completeness_score + accuracy_score + freshness_score) / 3
        
        return DataQualityReport(
            total_records=total,
            missing_values=missing_values,
            outliers=outliers,
            duplicates=duplicates,
            timestamp_range=timestamp_range,
            completeness_score=completeness_score,
            accuracy_score=accuracy_score,
            freshness_score=freshness_score,
            overall_score=overall_score
        )
    
    def is_data_acceptable(self, report: DataQualityReport) -> bool:
        """
        判断数据质量是否可接受
        
        Args:
            report: 数据质量报告
            
        Returns:
            是否可接受
        """
        return (report.completeness_score >= self.completeness_threshold and
                report.accuracy_score >= self.accuracy_threshold and
                report.overall_score >= 0.8)


class DataCollector:
    """
    数据采集器
    
    统一的数据采集接口，管理多个数据源和缓存。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None,
                 use_cache: bool = True, cache_ttl_hours: int = 1):
        """
        初始化数据采集器
        
        Args:
            config_manager: 配置管理器
            use_cache: 是否使用缓存
            cache_ttl_hours: 缓存TTL（小时）
        """
        self.config = (config_manager or get_config_manager()).get_config()
        self.use_cache = use_cache
        self.cache = DataCache(self.config.database.cache_path, cache_ttl_hours) if use_cache else None
        
        # 初始化数据源
        self.data_sources: Dict[CloudProvider, BaseDataSource] = {}
        self._init_data_sources()
        
        # 数据质量检查器
        self.quality_checker = DataQualityChecker()
        
        logger.info("数据采集器初始化完成")
    
    def _init_data_sources(self) -> None:
        """初始化数据源"""
        # AWS
        if self.config.aws.enabled:
            aws_source = AWSDataSource(self.config.aws)
            if aws_source.is_available():
                self.data_sources[CloudProvider.AWS] = aws_source
                logger.info("AWS数据源已添加")
            else:
                # 使用模拟数据源
                self.data_sources[CloudProvider.AWS] = SimulatedDataSource(
                    CloudProvider.AWS, self.config
                )
                logger.info("AWS使用模拟数据源")
        
        # Azure
        if self.config.azure.enabled:
            azure_source = AzureDataSource(self.config.azure)
            if azure_source.is_available():
                self.data_sources[CloudProvider.AZURE] = azure_source
                logger.info("Azure数据源已添加")
            else:
                self.data_sources[CloudProvider.AZURE] = SimulatedDataSource(
                    CloudProvider.AZURE, self.config
                )
                logger.info("Azure使用模拟数据源")
        
        # GCP
        if self.config.gcp.enabled:
            gcp_source = GCPDataSource(self.config.gcp)
            if gcp_source.is_available():
                self.data_sources[CloudProvider.GCP] = gcp_source
                logger.info("GCP数据源已添加")
            else:
                self.data_sources[CloudProvider.GCP] = SimulatedDataSource(
                    CloudProvider.GCP, self.config
                )
                logger.info("GCP使用模拟数据源")
        
        # 阿里云
        if self.config.alibaba.enabled:
            alibaba_source = AlibabaCloudDataSource(self.config.alibaba)
            if alibaba_source.is_available():
                self.data_sources[CloudProvider.ALIBABA] = alibaba_source
                logger.info("阿里云数据源已添加")
            else:
                self.data_sources[CloudProvider.ALIBABA] = SimulatedDataSource(
                    CloudProvider.ALIBABA, self.config
                )
                logger.info("阿里云使用模拟数据源")
    
    def collect_spot_prices(self, provider: CloudProvider, region: str, instance_type: str,
                           start_time: datetime, end_time: datetime,
                           force_refresh: bool = False) -> Tuple[List[SpotPriceData], DataQualityReport]:
        """
        采集Spot价格数据
        
        Args:
            provider: 云服务商
            region: 区域
            instance_type: 实例类型
            start_time: 开始时间
            end_time: 结束时间
            force_refresh: 强制刷新缓存
            
        Returns:
            (价格数据列表, 数据质量报告)
        """
        # 检查缓存
        if self.use_cache and not force_refresh:
            cached_data = self.cache.get_spot_prices(
                provider.value, region, instance_type, start_time, end_time
            )
            if cached_data:
                report = self.quality_checker.check_spot_prices(cached_data)
                if self.quality_checker.is_data_acceptable(report):
                    logger.info(f"使用缓存数据: {provider.value}/{region}/{instance_type}")
                    return cached_data, report
        
        # 从数据源获取
        if provider not in self.data_sources:
            raise ValueError(f"不支持的数据源: {provider}")
        
        source = self.data_sources[provider]
        data = source.fetch_spot_prices(region, instance_type, start_time, end_time)
        
        # 检查数据质量
        report = self.quality_checker.check_spot_prices(data)
        
        if not self.quality_checker.is_data_acceptable(report):
            logger.warning(f"数据质量不佳: 完整度={report.completeness_score:.2f}, "
                          f"准确度={report.accuracy_score:.2f}")
        
        # 缓存数据
        if self.use_cache and data:
            self.cache.set_spot_prices(provider.value, region, instance_type, 
                                      start_time, end_time, data)
        
        logger.info(f"已采集 {len(data)} 条价格数据: {provider.value}/{region}/{instance_type}")
        return data, report
    
    def collect_interruption_history(self, provider: CloudProvider, region: str, 
                                     instance_type: str, start_time: datetime, 
                                     end_time: datetime) -> List[InterruptionEvent]:
        """
        采集中断历史数据
        
        Args:
            provider: 云服务商
            region: 区域
            instance_type: 实例类型
            start_time: 开始时间
            end_time: 结束时间
            
        Returns:
            中断事件列表
        """
        if provider not in self.data_sources:
            raise ValueError(f"不支持的数据源: {provider}")
        
        source = self.data_sources[provider]
        data = source.fetch_interruption_history(region, instance_type, start_time, end_time)
        
        logger.info(f"已采集 {len(data)} 条中断事件: {provider.value}/{region}/{instance_type}")
        return data
    
    def collect_all_instances(self, start_time: datetime, end_time: datetime,
                             providers: Optional[List[CloudProvider]] = None) -> pd.DataFrame:
        """
        采集所有实例的价格数据
        
        Args:
            start_time: 开始时间
            end_time: 结束时间
            providers: 指定云服务商，None表示所有
            
        Returns:
            价格数据DataFrame
        """
        all_data = []
        
        target_providers = providers or list(self.data_sources.keys())
        
        for provider in target_providers:
            if provider not in self.data_sources:
                continue
            
            # 获取该服务商的实例列表
            instances = [inst for inst in self.config.instances 
                        if inst.provider == provider]
            
            for inst in instances:
                # 获取区域列表
                regions = []
                if provider == CloudProvider.AWS:
                    regions = self.config.aws.regions
                elif provider == CloudProvider.AZURE:
                    regions = self.config.azure.regions
                elif provider == CloudProvider.GCP:
                    regions = self.config.gcp.regions
                elif provider == CloudProvider.ALIBABA:
                    regions = self.config.alibaba.regions
                
                for region in regions[:3]:  # 限制区域数量以加快采集
                    try:
                        prices, _ = self.collect_spot_prices(
                            provider, region, inst.name, start_time, end_time
                        )
                        all_data.extend(prices)
                    except Exception as e:
                        logger.error(f"采集失败 {provider.value}/{region}/{inst.name}: {e}")
        
        # 转换为DataFrame
        if all_data:
            df_data = []
            for d in all_data:
                df_data.append({
                    'timestamp': d.timestamp,
                    'provider': d.provider.value,
                    'region': d.region,
                    'instance_type': d.instance_type,
                    'spot_price': d.spot_price,
                    'on_demand_price': d.on_demand_price,
                    'savings_percent': d.savings_percent,
                    'availability_zone': d.availability_zone
                })
            return pd.DataFrame(df_data)
        
        return pd.DataFrame()
    
    def clear_cache(self) -> int:
        """清理过期缓存"""
        if self.cache:
            return self.cache.clear_expired()
        return 0
    
    def get_data_source_status(self) -> Dict[CloudProvider, bool]:
        """
        获取数据源状态
        
        Returns:
            数据源可用性状态
        """
        return {
            provider: source.is_available()
            for provider, source in self.data_sources.items()
        }


if __name__ == "__main__":
    # 测试数据采集模块
    collector = DataCollector()
    
    # 测试模拟数据生成
    end_time = datetime.now()
    start_time = end_time - timedelta(days=7)
    
    print("\n=== 测试Spot价格采集 ===")
    prices, report = collector.collect_spot_prices(
        CloudProvider.AWS, "us-east-1", "m5.large", start_time, end_time
    )
    print(f"采集到 {len(prices)} 条价格数据")
    print(f"数据质量: 完整度={report.completeness_score:.2%}, "
          f"准确度={report.accuracy_score:.2%}, 综合={report.overall_score:.2%}")
    
    if prices:
        print(f"\n前5条数据:")
        for p in prices[:5]:
            print(f"  {p.timestamp}: ${p.spot_price:.4f} (节省 {p.savings_percent:.1f}%)")
    
    print("\n=== 测试中断事件采集 ===")
    interruptions = collector.collect_interruption_history(
        CloudProvider.AWS, "us-east-1", "m5.large", start_time, end_time
    )
    print(f"采集到 {len(interruptions)} 条中断事件")
    
    if interruptions:
        print(f"\n前5条事件:")
        for e in interruptions[:5]:
            print(f"  {e.timestamp}: {e.interruption_type}, 持续{e.duration_minutes:.1f}分钟")
    
    print("\n=== 数据源状态 ===")
    for provider, available in collector.get_data_source_status().items():
        print(f"  {provider.value}: {'可用' if available else '不可用'}")
