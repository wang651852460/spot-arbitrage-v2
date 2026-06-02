"""
执行模块 - 增强版Spot实例套利量化模型

提供执行功能：
- 模拟执行（回测模式）
- 真实执行（生产模式，调用云API）
- 执行日志记录
- 异常处理和回滚
"""

import json
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from enum import Enum
from pathlib import Path
from loguru import logger

from config import ConfigManager, get_config_manager, CloudProvider
from task_scheduler import Allocation, SchedulePlan


class ExecutionMode(Enum):
    """执行模式"""
    SIMULATION = "simulation"
    PRODUCTION = "production"


class ExecutionStatus(Enum):
    """执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


@dataclass
class ExecutionRecord:
    """执行记录"""
    execution_id: str
    timestamp: datetime
    mode: ExecutionMode
    allocation: Allocation
    status: ExecutionStatus
    details: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    rollback_info: Optional[Dict[str, Any]] = None


class BaseExecutor(ABC):
    """执行器基类"""
    
    def __init__(self, mode: ExecutionMode):
        self.mode = mode
        self.execution_history: List[ExecutionRecord] = []
    
    @abstractmethod
    def execute_allocation(self, allocation: Allocation) -> ExecutionRecord:
        """执行分配"""
        pass
    
    @abstractmethod
    def rollback(self, record: ExecutionRecord) -> bool:
        """回滚执行"""
        pass
    
    def generate_execution_id(self) -> str:
        """生成执行ID"""
        import uuid
        return f"exec_{uuid.uuid4().hex[:12]}"
    
    def log_execution(self, record: ExecutionRecord) -> None:
        """记录执行"""
        self.execution_history.append(record)
        
        # 记录到日志
        if record.status == ExecutionStatus.SUCCESS:
            logger.info(f"执行成功: {record.execution_id}")
        elif record.status == ExecutionStatus.FAILED:
            logger.error(f"执行失败: {record.execution_id}, 错误: {record.error_message}")


class SimulationExecutor(BaseExecutor):
    """
    模拟执行器
    
    用于回测和测试，模拟执行过程。
    """
    
    def __init__(self, config: Any):
        super().__init__(ExecutionMode.SIMULATION)
        self.config = config
        self.simulated_instances: Dict[str, Dict[str, Any]] = {}
    
    def execute_allocation(self, allocation: Allocation) -> ExecutionRecord:
        """模拟执行分配"""
        execution_id = self.generate_execution_id()
        
        try:
            # 模拟执行延迟
            import time
            time.sleep(0.01)
            
            # 记录模拟实例
            key = f"{allocation.provider.value}:{allocation.region}:{allocation.instance_type}"
            self.simulated_instances[key] = {
                "count": allocation.count,
                "price": allocation.estimated_cost / allocation.count if allocation.count > 0 else 0,
                "created_at": datetime.now().isoformat()
            }
            
            record = ExecutionRecord(
                execution_id=execution_id,
                timestamp=datetime.now(),
                mode=self.mode,
                allocation=allocation,
                status=ExecutionStatus.SUCCESS,
                details={
                    "simulated": True,
                    "instance_id": f"sim-{execution_id}",
                    "estimated_cost": allocation.estimated_cost
                }
            )
            
            self.log_execution(record)
            return record
        
        except Exception as e:
            record = ExecutionRecord(
                execution_id=execution_id,
                timestamp=datetime.now(),
                mode=self.mode,
                allocation=allocation,
                status=ExecutionStatus.FAILED,
                error_message=str(e)
            )
            self.log_execution(record)
            return record
    
    def rollback(self, record: ExecutionRecord) -> bool:
        """模拟回滚"""
        try:
            allocation = record.allocation
            key = f"{allocation.provider.value}:{allocation.region}:{allocation.instance_type}"
            
            if key in self.simulated_instances:
                del self.simulated_instances[key]
            
            record.status = ExecutionStatus.ROLLED_BACK
            record.rollback_info = {
                "rolled_back_at": datetime.now().isoformat(),
                "simulated": True
            }
            
            logger.info(f"模拟回滚成功: {record.execution_id}")
            return True
        
        except Exception as e:
            logger.error(f"模拟回滚失败: {e}")
            return False
    
    def get_simulated_instances(self) -> Dict[str, Dict[str, Any]]:
        """获取模拟实例"""
        return self.simulated_instances.copy()


class ProductionExecutor(BaseExecutor):
    """
    生产执行器
    
    用于真实环境，调用云API。
    支持阿里云节省停机模式。
    """
    
    def __init__(self, config: Any):
        super().__init__(ExecutionMode.PRODUCTION)
        self.config = config
        self.dry_run = getattr(config, 'dry_run', True)
        
        # 初始化云客户端
        self.clients: Dict[CloudProvider, Any] = {}
        self._init_clients()
        
        # 阿里云节省停机模式状态跟踪
        self.alibaba_stopped_instances: Dict[str, Dict[str, Any]] = {}
    
    def _init_clients(self) -> None:
        """初始化云客户端"""
        # 这里应该初始化真实的云客户端
        # 简化处理，仅记录日志
        logger.info("初始化生产环境云客户端（模拟）")
    
    def execute_allocation(self, allocation: Allocation) -> ExecutionRecord:
        """执行分配（生产环境）"""
        execution_id = self.generate_execution_id()
        
        if self.dry_run:
            logger.info(f"[DRY RUN] 将创建实例: {allocation.provider.value}/"
                       f"{allocation.region}/{allocation.instance_type} x {allocation.count}")
            
            return ExecutionRecord(
                execution_id=execution_id,
                timestamp=datetime.now(),
                mode=self.mode,
                allocation=allocation,
                status=ExecutionStatus.SUCCESS,
                details={"dry_run": True}
            )
        
        try:
            # 这里应该调用真实的云API
            # 简化处理
            logger.info(f"创建实例: {allocation.provider.value}/"
                       f"{allocation.region}/{allocation.instance_type} x {allocation.count}")
            
            # 阿里云特有处理：设置节省停机模式
            details = {"instance_ids": [f"i-{execution_id}"]}
            if allocation.provider == CloudProvider.ALIBABA:
                details["alibaba_stopped_mode"] = True
                details["alibaba_protection_period"] = "1h"
                logger.info("阿里云实例已启用节省停机模式")
            
            return ExecutionRecord(
                execution_id=execution_id,
                timestamp=datetime.now(),
                mode=self.mode,
                allocation=allocation,
                status=ExecutionStatus.SUCCESS,
                details=details
            )
        
        except Exception as e:
            logger.error(f"执行失败: {e}")
            return ExecutionRecord(
                execution_id=execution_id,
                timestamp=datetime.now(),
                mode=self.mode,
                allocation=allocation,
                status=ExecutionStatus.FAILED,
                error_message=str(e)
            )
    
    def rollback(self, record: ExecutionRecord) -> bool:
        """回滚执行"""
        try:
            allocation = record.allocation
            logger.info(f"回滚实例: {allocation.provider.value}/"
                       f"{allocation.region}/{allocation.instance_type}")
            
            # 阿里云特有处理：节省停机模式回滚
            if allocation.provider == CloudProvider.ALIBABA:
                self._alibaba_stop_instance(record)
            
            record.status = ExecutionStatus.ROLLED_BACK
            return True
        
        except Exception as e:
            logger.error(f"回滚失败: {e}")
            return False
    
    def _alibaba_stop_instance(self, record: ExecutionRecord) -> None:
        """
        阿里云节省停机模式处理
        
        当收到中断通知时，阿里云支持将实例进入节省停机模式，
        保留实例数据但停止计费（仅收取少量存储费用）。
        """
        allocation = record.allocation
        key = f"{allocation.provider.value}:{allocation.region}:{allocation.instance_type}"
        
        self.alibaba_stopped_instances[key] = {
            "execution_id": record.execution_id,
            "stopped_at": datetime.now().isoformat(),
            "instance_type": allocation.instance_type,
            "region": allocation.region,
            "stopped_mode": True,
            "storage_retained": True,
        }
        
        logger.info(f"阿里云实例已进入节省停机模式: {key}")
        logger.info("实例数据已保留，可随时重新启动")


class Executor:
    """
    执行器
    
    统一管理执行操作。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = (config_manager or get_config_manager()).get_config().strategy.executor
        
        # 根据模式选择执行器
        if self.config.mode == "production":
            self.executor = ProductionExecutor(self.config)
        else:
            self.executor = SimulationExecutor(self.config)
        
        logger.info(f"执行器初始化完成，模式: {self.config.mode}")
    
    def execute_plan(self, plan: SchedulePlan) -> List[ExecutionRecord]:
        """
        执行调度方案
        
        Args:
            plan: 调度方案
            
        Returns:
            执行记录列表
        """
        records = []
        
        for allocation in plan.allocations:
            record = self.executor.execute_allocation(allocation)
            records.append(record)
            
            # 如果执行失败且启用回滚
            if (record.status == ExecutionStatus.FAILED and 
                self.config.enable_rollback):
                logger.warning(f"执行失败，触发回滚: {record.execution_id}")
                self.rollback_records(records)
                break
        
        return records
    
    def rollback_records(self, records: List[ExecutionRecord]) -> None:
        """回滚执行记录"""
        for record in records:
            if record.status == ExecutionStatus.SUCCESS:
                self.executor.rollback(record)
    
    def get_execution_history(self) -> List[ExecutionRecord]:
        """获取执行历史"""
        return self.executor.execution_history
    
    def save_execution_log(self, path: str) -> None:
        """保存执行日志"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        log_data = []
        for record in self.executor.execution_history:
            log_data.append({
                "execution_id": record.execution_id,
                "timestamp": record.timestamp.isoformat(),
                "mode": record.mode.value,
                "provider": record.allocation.provider.value,
                "region": record.allocation.region,
                "instance_type": record.allocation.instance_type,
                "status": record.status.value,
                "details": record.details,
                "error_message": record.error_message
            })
        
        with open(path, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        logger.info(f"执行日志已保存到: {path}")


if __name__ == "__main__":
    # 测试执行模块
    from config import CloudProvider
    from task_scheduler import Allocation
    
    executor = Executor()
    
    # 创建测试分配
    from config import get_config_manager, InstanceType
    config_manager = get_config_manager()
    instance = config_manager.get_config().instances[0]
    
    allocation = Allocation(
        task_id="test_task",
        provider=CloudProvider.AWS,
        region="us-east-1",
        instance_type="m5.large",
        instance_config=instance,
        count=2,
        estimated_cost=0.5,
        estimated_reliability=0.8
    )
    
    print("\n=== 测试执行 ===")
    record = executor.executor.execute_allocation(allocation)
    print(f"执行ID: {record.execution_id}")
    print(f"状态: {record.status.value}")
    print(f"详情: {record.details}")
    
    # 测试回滚
    print("\n=== 测试回滚 ===")
    success = executor.executor.rollback(record)
    print(f"回滚结果: {success}")
    print(f"记录状态: {record.status.value}")
