"""
配置模块测试
"""

import pytest
import sys
from pathlib import Path

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import (
    ConfigManager, CloudProvider, InstanceType, StrategyMode,
    get_config_manager, reset_config_manager
)


class TestConfigManager:
    """测试配置管理器"""
    
    def setup_method(self):
        """每个测试方法前执行"""
        reset_config_manager()
    
    def test_singleton(self):
        """测试单例模式"""
        cm1 = get_config_manager()
        cm2 = get_config_manager()
        assert cm1 is cm2
    
    def test_default_config(self):
        """测试默认配置"""
        cm = ConfigManager()
        config = cm.get_config()
        
        assert config.project_name == "SpotArbitrageV2"
        assert config.version == "2.0.0"
        assert len(config.instances) > 0
    
    def test_get_instances_by_provider(self):
        """测试按云服务商获取实例"""
        cm = ConfigManager()
        aws_instances = cm.get_instances_by_provider(CloudProvider.AWS)
        
        assert len(aws_instances) > 0
        for inst in aws_instances:
            assert inst.provider == CloudProvider.AWS
    
    def test_get_instances_by_type(self):
        """测试按类型获取实例"""
        cm = ConfigManager()
        gpu_instances = cm.get_instances_by_type(InstanceType.GPU)
        
        for inst in gpu_instances:
            assert inst.instance_type == InstanceType.GPU
    
    def test_get_instance_by_name(self):
        """测试按名称获取实例"""
        cm = ConfigManager()
        instance = cm.get_instance_by_name("m5.large")
        
        assert instance is not None
        assert instance.name == "m5.large"
    
    def test_instance_not_found(self):
        """测试实例不存在的情况"""
        cm = ConfigManager()
        instance = cm.get_instance_by_name("nonexistent")
        
        assert instance is None


class TestEnums:
    """测试枚举类型"""
    
    def test_cloud_provider_values(self):
        """测试云服务商枚举值"""
        assert CloudProvider.AWS.value == "aws"
        assert CloudProvider.AZURE.value == "azure"
        assert CloudProvider.GCP.value == "gcp"
    
    def test_instance_type_values(self):
        """测试实例类型枚举值"""
        assert InstanceType.GPU.value == "gpu"
        assert InstanceType.CPU.value == "cpu"
        assert InstanceType.ARM.value == "arm"
    
    def test_strategy_mode_values(self):
        """测试策略模式枚举值"""
        assert StrategyMode.BACKTEST.value == "backtest"
        assert StrategyMode.LIVE.value == "live"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
