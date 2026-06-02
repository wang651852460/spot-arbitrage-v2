"""
任务调度模块 - 增强版Spot实例套利量化模型

提供多种调度优化算法：
- 线性规划优化
- 遗传算法优化
- 动态重调度
- 跨云调度优化
"""

import random
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Callable
from enum import Enum
from loguru import logger

# 尝试导入优化库
try:
    from scipy.optimize import linprog, minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logger.warning("scipy未安装，线性规划功能受限")

from config import ConfigManager, get_config_manager, SchedulerConfig, CloudProvider, InstanceConfig


class OptimizationMethod(Enum):
    """优化方法枚举"""
    LINEAR_PROGRAMMING = "linear_programming"
    GENETIC_ALGORITHM = "genetic_algorithm"
    GREEDY = "greedy"


@dataclass
class TaskRequirement:
    """任务需求"""
    task_id: str
    vcpus: int
    memory_gb: float
    gpu_count: int = 0
    duration_hours: float = 1.0
    deadline: Optional[datetime] = None
    priority: int = 1  # 1-10，数字越大优先级越高
    preferred_providers: Optional[List[CloudProvider]] = None
    preferred_regions: Optional[List[str]] = None


@dataclass
class Allocation:
    """资源分配方案"""
    task_id: str
    provider: CloudProvider
    region: str
    instance_type: str
    instance_config: InstanceConfig
    count: int
    estimated_cost: float
    estimated_reliability: float
    availability_zone: Optional[str] = None


@dataclass
class SchedulePlan:
    """调度方案"""
    allocations: List[Allocation]
    total_cost: float
    total_reliability: float
    avg_latency: float
    diversification_score: float
    created_at: datetime = field(default_factory=datetime.now)
    optimization_method: str = ""
    
    def __post_init__(self):
        """计算综合评分"""
        # 成本越低越好，可靠性越高越好
        self.score = (self.total_reliability * 0.4 + 
                     (1 / (1 + self.total_cost)) * 0.4 +
                     self.diversification_score * 0.2)


class LinearProgrammingScheduler:
    """
    线性规划调度器
    
    使用线性规划求解最优资源分配。
    """
    
    def __init__(self, config: SchedulerConfig):
        self.config = config
    
    def optimize(self, tasks: List[TaskRequirement],
                 available_instances: List[InstanceConfig],
                 price_data: Dict[str, float]) -> Optional[SchedulePlan]:
        """
        使用线性规划优化调度
        
        Args:
            tasks: 任务列表
            available_instances: 可用实例列表
            price_data: 实例价格字典 {provider:region:instance_type: price}
            
        Returns:
            调度方案
        """
        if not SCIPY_AVAILABLE:
            logger.warning("scipy未安装，使用贪心算法")
            return None
        
        if not tasks or not available_instances:
            return None
        
        # 构建优化问题
        # 变量：每个任务分配到每种实例的数量
        n_tasks = len(tasks)
        n_instances = len(available_instances)
        
        # 目标：最小化成本
        c = []
        for task in tasks:
            for inst in available_instances:
                key = f"{inst.provider.value}:{inst.region}:{inst.name}"
                price = price_data.get(key, inst.baseline_price * 0.6)
                c.append(price * task.duration_hours)
        
        # 约束条件
        A_eq = []
        b_eq = []
        
        # 每个任务必须满足资源需求
        for i, task in enumerate(tasks):
            row = [0] * (n_tasks * n_instances)
            for j, inst in enumerate(available_instances):
                idx = i * n_instances + j
                # 计算该实例能满足的资源比例
                vcpu_ratio = inst.vcpus / max(task.vcpus, 1)
                mem_ratio = inst.memory_gb / max(task.memory_gb, 1)
                row[idx] = min(vcpu_ratio, mem_ratio)
            A_eq.append(row)
            b_eq.append(1.0)  # 至少满足100%需求
        
        # 边界条件
        bounds = [(0, None) for _ in range(n_tasks * n_instances)]
        
        try:
            # 求解
            result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
            
            if result.success:
                allocations = []
                x = result.x
                
                for i, task in enumerate(tasks):
                    for j, inst in enumerate(available_instances):
                        idx = i * n_instances + j
                        count = int(round(x[idx]))
                        if count > 0:
                            key = f"{inst.provider.value}:{inst.region}:{inst.name}"
                            price = price_data.get(key, inst.baseline_price * 0.6)
                            
                            allocations.append(Allocation(
                                task_id=task.task_id,
                                provider=inst.provider,
                                region=inst.region,
                                instance_type=inst.name,
                                instance_config=inst,
                                count=count,
                                estimated_cost=price * count * task.duration_hours,
                                estimated_reliability=0.8  # 默认可靠性
                            ))
                
                total_cost = sum(a.estimated_cost for a in allocations)
                avg_reliability = np.mean([a.estimated_reliability for a in allocations]) if allocations else 0
                
                return SchedulePlan(
                    allocations=allocations,
                    total_cost=total_cost,
                    total_reliability=avg_reliability,
                    avg_latency=50.0,
                    diversification_score=self._calc_diversification(allocations),
                    optimization_method="linear_programming"
                )
        
        except Exception as e:
            logger.error(f"线性规划求解失败: {e}")
        
        return None
    
    def _calc_diversification(self, allocations: List[Allocation]) -> float:
        """计算分散度评分"""
        if not allocations:
            return 0.0
        
        providers = set(a.provider for a in allocations)
        regions = set(a.region for a in allocations)
        
        # 分散度 = 云服务商数量 * 0.3 + 区域数量 * 0.2 + 实例类型数量 * 0.1
        score = len(providers) * 0.3 + len(regions) * 0.2
        
        return min(1.0, score)


class GeneticAlgorithmScheduler:
    """
    遗传算法调度器
    
    使用遗传算法求解大规模调度问题。
    """
    
    def __init__(self, config: SchedulerConfig):
        self.config = config
        self.population_size = config.ga_population_size
        self.generations = config.ga_generations
        self.mutation_rate = config.ga_mutation_rate
        self.crossover_rate = config.ga_crossover_rate
    
    def optimize(self, tasks: List[TaskRequirement],
                 available_instances: List[InstanceConfig],
                 price_data: Dict[str, float]) -> Optional[SchedulePlan]:
        """
        使用遗传算法优化调度
        
        Args:
            tasks: 任务列表
            available_instances: 可用实例列表
            price_data: 实例价格字典
            
        Returns:
            调度方案
        """
        if not tasks or not available_instances:
            return None
        
        n_tasks = len(tasks)
        n_instances = len(available_instances)
        
        # 初始化种群
        population = self._init_population(n_tasks, n_instances)
        
        best_individual = None
        best_fitness = -float('inf')
        
        for generation in range(self.generations):
            # 评估适应度
            fitness_scores = [
                self._evaluate_fitness(ind, tasks, available_instances, price_data)
                for ind in population
            ]
            
            # 更新最佳个体
            for i, fitness in enumerate(fitness_scores):
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_individual = population[i].copy()
            
            # 选择
            selected = self._select(population, fitness_scores)
            
            # 交叉
            offspring = self._crossover(selected)
            
            # 变异
            offspring = self._mutate(offspring, n_instances)
            
            population = offspring
            
            if (generation + 1) % 10 == 0:
                logger.debug(f"Generation {generation + 1}: Best fitness = {best_fitness:.4f}")
        
        # 构建最终方案
        if best_individual is not None:
            return self._build_schedule(best_individual, tasks, available_instances, price_data)
        
        return None
    
    def _init_population(self, n_tasks: int, n_instances: int) -> List[np.ndarray]:
        """初始化种群"""
        population = []
        for _ in range(self.population_size):
            # 每个任务随机选择一个实例类型
            individual = np.random.randint(0, n_instances, size=n_tasks)
            population.append(individual)
        return population
    
    def _evaluate_fitness(self, individual: np.ndarray,
                         tasks: List[TaskRequirement],
                         instances: List[InstanceConfig],
                         price_data: Dict[str, float]) -> float:
        """评估个体适应度"""
        total_cost = 0
        total_reliability = 0
        providers = set()
        regions = set()
        
        for i, task in enumerate(tasks):
            inst_idx = individual[i]
            inst = instances[inst_idx]
            
            key = f"{inst.provider.value}:{inst.region}:{inst.name}"
            price = price_data.get(key, inst.baseline_price * 0.6)
            
            total_cost += price * task.duration_hours
            total_reliability += 0.8  # 简化处理
            providers.add(inst.provider)
            regions.add(inst.region)
        
        # 适应度函数：成本越低越好，可靠性越高越好，分散度越高越好
        cost_score = 1 / (1 + total_cost)
        reliability_score = total_reliability / len(tasks)
        diversification_score = (len(providers) * 0.3 + len(regions) * 0.2)
        
        fitness = (cost_score * self.config.cost_weight +
                  reliability_score * self.config.reliability_weight +
                  diversification_score * self.config.latency_weight)
        
        return fitness
    
    def _select(self, population: List[np.ndarray], 
               fitness_scores: List[float]) -> List[np.ndarray]:
        """选择操作（锦标赛选择）"""
        selected = []
        for _ in range(len(population)):
            # 随机选择两个个体
            idx1, idx2 = random.sample(range(len(population)), 2)
            # 选择适应度更高的
            if fitness_scores[idx1] > fitness_scores[idx2]:
                selected.append(population[idx1].copy())
            else:
                selected.append(population[idx2].copy())
        return selected
    
    def _crossover(self, population: List[np.ndarray]) -> List[np.ndarray]:
        """交叉操作"""
        offspring = []
        
        for i in range(0, len(population), 2):
            parent1 = population[i]
            parent2 = population[(i + 1) % len(population)]
            
            if random.random() < self.crossover_rate:
                # 单点交叉
                point = random.randint(1, len(parent1) - 1)
                child1 = np.concatenate([parent1[:point], parent2[point:]])
                child2 = np.concatenate([parent2[:point], parent1[point:]])
                offspring.extend([child1, child2])
            else:
                offspring.extend([parent1.copy(), parent2.copy()])
        
        return offspring[:len(population)]
    
    def _mutate(self, population: List[np.ndarray], n_instances: int) -> List[np.ndarray]:
        """变异操作"""
        for individual in population:
            if random.random() < self.mutation_rate:
                # 随机选择一个基因进行变异
                idx = random.randint(0, len(individual) - 1)
                individual[idx] = random.randint(0, n_instances - 1)
        
        return population
    
    def _build_schedule(self, individual: np.ndarray,
                       tasks: List[TaskRequirement],
                       instances: List[InstanceConfig],
                       price_data: Dict[str, float]) -> SchedulePlan:
        """构建调度方案"""
        allocations = []
        
        for i, task in enumerate(tasks):
            inst = instances[individual[i]]
            key = f"{inst.provider.value}:{inst.region}:{inst.name}"
            price = price_data.get(key, inst.baseline_price * 0.6)
            
            allocations.append(Allocation(
                task_id=task.task_id,
                provider=inst.provider,
                region=inst.region,
                instance_type=inst.name,
                instance_config=inst,
                count=1,
                estimated_cost=price * task.duration_hours,
                estimated_reliability=0.8
            ))
        
        total_cost = sum(a.estimated_cost for a in allocations)
        avg_reliability = np.mean([a.estimated_reliability for a in allocations])
        
        providers = set(a.provider for a in allocations)
        regions = set(a.region for a in allocations)
        diversification = min(1.0, len(providers) * 0.3 + len(regions) * 0.2)
        
        return SchedulePlan(
            allocations=allocations,
            total_cost=total_cost,
            total_reliability=avg_reliability,
            avg_latency=50.0,
            diversification_score=diversification,
            optimization_method="genetic_algorithm"
        )


class GreedyScheduler:
    """
    贪心调度器
    
    简单的贪心算法，按成本最低优先分配。
    """
    
    def optimize(self, tasks: List[TaskRequirement],
                 available_instances: List[InstanceConfig],
                 price_data: Dict[str, float]) -> SchedulePlan:
        """贪心优化调度"""
        allocations = []
        
        for task in tasks:
            best_instance = None
            best_cost = float('inf')
            
            for inst in available_instances:
                # 检查资源是否满足
                if (inst.vcpus >= task.vcpus and 
                    inst.memory_gb >= task.memory_gb and
                    inst.gpu_count >= task.gpu_count):
                    
                    # 检查偏好
                    if task.preferred_providers and inst.provider not in task.preferred_providers:
                        continue
                    if task.preferred_regions and inst.region not in task.preferred_regions:
                        continue
                    
                    key = f"{inst.provider.value}:{inst.region}:{inst.name}"
                    price = price_data.get(key, inst.baseline_price * 0.6)
                    cost = price * task.duration_hours
                    
                    if cost < best_cost:
                        best_cost = cost
                        best_instance = inst
            
            if best_instance:
                allocations.append(Allocation(
                    task_id=task.task_id,
                    provider=best_instance.provider,
                    region=best_instance.region,
                    instance_type=best_instance.name,
                    instance_config=best_instance,
                    count=1,
                    estimated_cost=best_cost,
                    estimated_reliability=0.8
                ))
        
        total_cost = sum(a.estimated_cost for a in allocations)
        avg_reliability = np.mean([a.estimated_reliability for a in allocations]) if allocations else 0
        
        providers = set(a.provider for a in allocations)
        regions = set(a.region for a in allocations)
        diversification = min(1.0, len(providers) * 0.3 + len(regions) * 0.2)
        
        return SchedulePlan(
            allocations=allocations,
            total_cost=total_cost,
            total_reliability=avg_reliability,
            avg_latency=50.0,
            diversification_score=diversification,
            optimization_method="greedy"
        )


class TaskScheduler:
    """
    任务调度器
    
    统一管理多种调度算法，提供调度优化接口。
    支持阿里云1小时保护期对调度的影响。
    """
    
    def __init__(self, config_manager: Optional[ConfigManager] = None):
        self.config = (config_manager or get_config_manager()).get_config().strategy.scheduler
        
        # 初始化调度器
        self.lp_scheduler = LinearProgrammingScheduler(self.config)
        self.ga_scheduler = GeneticAlgorithmScheduler(self.config)
        self.greedy_scheduler = GreedyScheduler()
        
        # 当前调度方案
        self.current_plan: Optional[SchedulePlan] = None
        self.last_schedule_time: Optional[datetime] = None
        
        # 阿里云保护期配置（小时）
        self.alibaba_protection_hours = 1  # 阿里云1小时保护期
    
    def schedule(self, tasks: List[TaskRequirement],
                available_instances: List[InstanceConfig],
                price_data: Dict[str, float],
                method: Optional[str] = None) -> SchedulePlan:
        """
        执行调度
        
        Args:
            tasks: 任务列表
            available_instances: 可用实例列表
            price_data: 价格数据
            method: 调度方法，None则使用配置值
            
        Returns:
            调度方案
        """
        opt_method = method or self.config.optimization_method
        
        logger.info(f"开始调度优化，方法: {opt_method}, 任务数: {len(tasks)}")
        
        if opt_method == "linear_programming":
            plan = self.lp_scheduler.optimize(tasks, available_instances, price_data)
            if plan is None:
                logger.warning("线性规划失败，使用贪心算法")
                plan = self.greedy_scheduler.optimize(tasks, available_instances, price_data)
        
        elif opt_method == "genetic_algorithm":
            plan = self.ga_scheduler.optimize(tasks, available_instances, price_data)
            if plan is None:
                logger.warning("遗传算法失败，使用贪心算法")
                plan = self.greedy_scheduler.optimize(tasks, available_instances, price_data)
        
        else:
            plan = self.greedy_scheduler.optimize(tasks, available_instances, price_data)
        
        self.current_plan = plan
        self.last_schedule_time = datetime.now()
        
        logger.info(f"调度完成: 总成本=${plan.total_cost:.2f}, "
                   f"可靠性={plan.total_reliability:.2%}, "
                   f"分散度={plan.diversification_score:.2f}")
        
        return plan
    
    def should_reschedule(self, price_change_threshold: float = 0.1) -> bool:
        """
        判断是否需要重新调度
        
        Args:
            price_change_threshold: 价格变化阈值
            
        Returns:
            是否需要重新调度
        """
        if not self.config.enable_dynamic_rescheduling:
            return False
        
        if self.last_schedule_time is None:
            return True
        
        # 检查时间间隔
        interval = timedelta(minutes=self.config.rescheduling_interval_minutes)
        if datetime.now() - self.last_schedule_time > interval:
            return True
        
        # 阿里云保护期检查：如果当前方案中有阿里云实例且在保护期内，不重调度
        if self.current_plan:
            for alloc in self.current_plan.allocations:
                if (alloc.provider == CloudProvider.ALIBABA and 
                    self.alibaba_protection_hours > 0):
                    elapsed = (datetime.now() - self.last_schedule_time).total_seconds() / 3600
                    if elapsed < self.alibaba_protection_hours:
                        logger.debug("阿里云实例在保护期内，跳过重调度")
                        return False
        
        return False
    
    def reschedule(self, tasks: List[TaskRequirement],
                  available_instances: List[InstanceConfig],
                  price_data: Dict[str, float]) -> Optional[SchedulePlan]:
        """
        重新调度
        
        Args:
            tasks: 任务列表
            available_instances: 可用实例列表
            price_data: 价格数据
            
        Returns:
            新的调度方案，如果不需要重新调度则返回None
        """
        if not self.should_reschedule():
            return None
        
        logger.info("触发重新调度")
        return self.schedule(tasks, available_instances, price_data)
    
    def get_current_plan(self) -> Optional[SchedulePlan]:
        """获取当前调度方案"""
        return self.current_plan
    
    def estimate_cost(self, allocations: List[Allocation], 
                     duration_hours: float = 1.0) -> float:
        """估算成本"""
        return sum(a.estimated_cost for a in allocations)


if __name__ == "__main__":
    # 测试调度模块
    from config import get_config_manager, InstanceType
    
    config_manager = get_config_manager()
    scheduler = TaskScheduler(config_manager)
    
    # 创建测试任务
    tasks = [
        TaskRequirement("task_1", vcpus=4, memory_gb=16, duration_hours=2),
        TaskRequirement("task_2", vcpus=8, memory_gb=32, duration_hours=4),
        TaskRequirement("task_3", vcpus=2, memory_gb=8, duration_hours=1),
    ]
    
    # 获取可用实例
    instances = config_manager.get_config().instances[:10]
    
    # 模拟价格数据
    price_data = {}
    for inst in instances:
        key = f"{inst.provider.value}:{inst.region}:{inst.name}"
        price_data[key] = inst.baseline_price * 0.6
    
    print("\n=== 测试贪心调度 ===")
    plan = scheduler.schedule(tasks, instances, price_data, method="greedy")
    print(f"总成本: ${plan.total_cost:.2f}")
    print(f"可靠性: {plan.total_reliability:.2%}")
    print(f"分散度: {plan.diversification_score:.2f}")
    print(f"分配方案:")
    for alloc in plan.allocations:
        print(f"  {alloc.task_id} -> {alloc.provider.value}/{alloc.region}/{alloc.instance_type}")
    
    print("\n=== 测试遗传算法调度 ===")
    plan_ga = scheduler.schedule(tasks, instances, price_data, method="genetic_algorithm")
    print(f"总成本: ${plan_ga.total_cost:.2f}")
    print(f"可靠性: {plan_ga.total_reliability:.2%}")
    print(f"分散度: {plan_ga.diversification_score:.2f}")
