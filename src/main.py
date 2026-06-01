"""
主程序 - 增强版Spot实例套利量化模型

提供命令行接口，支持多种运行模式：
- backtest: 回测模式
- live: 实盘模式
- train: 训练模式
- dashboard: 仪表板模式
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from loguru import logger

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import ConfigManager, get_config_manager, StrategyMode
from data_collector import DataCollector
from price_predictor import PricePredictor
from interruption_analyzer import InterruptionAnalyzer
from task_scheduler import TaskScheduler
from risk_manager import RiskManager
from executor import Executor
from visualization import Visualizer
from backtester import Backtester


def setup_logging(config_path: Optional[str] = None) -> None:
    """设置日志"""
    config_manager = ConfigManager(config_path)
    # 日志已在ConfigManager中设置


def run_backtest(args: argparse.Namespace) -> None:
    """运行回测"""
    logger.info("=" * 50)
    logger.info("启动回测模式")
    logger.info("=" * 50)
    
    # 初始化配置
    config_manager = ConfigManager(args.config)
    
    # 初始化回测器
    backtester = Backtester(config_manager)
    
    # 解析日期
    end_date = datetime.now()
    if args.days:
        start_date = end_date - timedelta(days=args.days)
    elif args.start_date and args.end_date:
        start_date = datetime.strptime(args.start_date, "%Y-%m-%d")
        end_date = datetime.strptime(args.end_date, "%Y-%m-%d")
    else:
        start_date = end_date - timedelta(days=30)
    
    # 运行回测
    result = backtester.run_backtest(start_date, end_date)
    
    # 输出结果
    print("\n" + "=" * 50)
    print("回测结果")
    print("=" * 50)
    print(f"回测期间: {result.start_date.date()} 至 {result.end_date.date()}")
    print(f"初始资金: ${result.initial_capital:,.2f}")
    print(f"最终资金: ${result.final_capital:,.2f}")
    print(f"总收益率: {result.total_return_pct:.2f}%")
    print(f"年化收益: {result.annualized_return:.2f}%")
    print(f"最大回撤: {result.max_drawdown:.2f}%")
    print(f"夏普比率: {result.sharpe_ratio:.2f}")
    print(f"波动率: {result.volatility:.2f}%")
    print("=" * 50)
    
    # 生成报告
    if args.report:
        report_path = backtester.generate_report(result, args.report)
        print(f"\n报告已保存到: {report_path}")
    
    # 蒙特卡洛模拟
    if args.monte_carlo:
        print("\n运行蒙特卡洛模拟...")
        mc_result = backtester.monte_carlo_simulation(
            n_simulations=args.mc_iterations
        )
        print(f"平均收益: {mc_result.get('mean_return', 0):.2f}%")
        print(f"收益标准差: {mc_result.get('std_return', 0):.2f}%")
        print(f"盈利概率: {mc_result.get('probability_of_profit', 0):.1f}%")
    
    # 敏感性分析
    if args.sensitivity:
        print("\n运行敏感性分析...")
        sens_result = backtester.sensitivity_analysis()
        print(f"分析了 {len(sens_result)} 个参数")


def run_live(args: argparse.Namespace) -> None:
    """运行实盘模式"""
    logger.info("=" * 50)
    logger.info("启动实盘模式")
    logger.info("=" * 50)
    
    # 初始化配置
    config_manager = ConfigManager(args.config)
    config = config_manager.get_config()
    
    # 检查执行模式
    if config.strategy.executor.mode != "production":
        logger.warning("当前为模拟模式，如需实盘请修改配置")
    
    # 初始化组件
    data_collector = DataCollector(config_manager)
    price_predictor = PricePredictor(config_manager)
    interruption_analyzer = InterruptionAnalyzer(config_manager)
    task_scheduler = TaskScheduler(config_manager)
    risk_manager = RiskManager(config_manager)
    executor = Executor(config_manager)
    
    logger.info("所有组件初始化完成")
    logger.info(f"执行模式: {config.strategy.executor.mode}")
    
    # 主循环（简化）
    try:
        while True:
            logger.info("执行策略循环...")
            # 这里应该实现完整的策略逻辑
            import time
            time.sleep(60)  # 每分钟执行一次
    except KeyboardInterrupt:
        logger.info("收到停止信号，正在退出...")


def run_train(args: argparse.Namespace) -> None:
    """运行训练模式"""
    logger.info("=" * 50)
    logger.info("启动训练模式")
    logger.info("=" * 50)
    
    # 初始化配置
    config_manager = ConfigManager(args.config)
    
    # 初始化组件
    data_collector = DataCollector(config_manager)
    price_predictor = PricePredictor(config_manager)
    
    # 采集训练数据
    logger.info("采集训练数据...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.train_days)
    
    price_data = data_collector.collect_all_instances(start_date, end_date)
    
    if price_data.empty:
        logger.error("没有获取到训练数据")
        return
    
    logger.info(f"获取到 {len(price_data)} 条训练数据")
    
    # 训练模型
    logger.info("开始训练价格预测模型...")
    results = price_predictor.train(price_data, auto_select=True)
    
    # 输出结果
    print("\n" + "=" * 50)
    print("模型训练结果")
    print("=" * 50)
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  RMSE: {metrics.rmse:.4f}")
        print(f"  MAE: {metrics.mae:.4f}")
        print(f"  MAPE: {metrics.mape:.2f}%")
        print(f"  R²: {metrics.r2:.4f}")
    print("=" * 50)
    
    # 保存模型
    if args.save_model:
        price_predictor.save_models(args.save_model)
        print(f"\n模型已保存到: {args.save_model}")


def run_dashboard(args: argparse.Namespace) -> None:
    """运行仪表板模式"""
    logger.info("=" * 50)
    logger.info("启动仪表板模式")
    logger.info("=" * 50)
    
    # Streamlit需要通过streamlit run命令启动
    import subprocess
    
    dashboard_path = Path(__file__).parent / "web_dashboard.py"
    
    # 构建streamlit命令 - 使用python -m streamlit确保在当前环境中运行
    cmd = [sys.executable, "-m", "streamlit", "run", str(dashboard_path)]
    
    # 添加可选参数
    if args.port:
        cmd.extend(["--server.port", str(args.port)])
    if args.theme:
        cmd.extend(["--theme.base", args.theme])
    
    logger.info(f"执行命令: {' '.join(cmd)}")
    print(f"\n启动Streamlit仪表板...")
    print(f"浏览器访问: http://localhost:{args.port or 8501}")
    print("按 Ctrl+C 停止\n")
    
    try:
        subprocess.run(cmd, check=False)
    except FileNotFoundError:
        logger.error("streamlit未安装")
        print("请安装streamlit: pip install streamlit")
        sys.exit(1)


def create_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        prog="spot_arbitrage_v2",
        description="增强版Spot实例套利量化模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行回测
  python main.py backtest --days 30 --report results/backtest.html
  
  # 运行实盘
  python main.py live --config config/production.yaml
  
  # 训练模型
  python main.py train --train-days 60 --save-model models/
  
  # 启动仪表板
  python main.py dashboard
        """
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="配置文件路径"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="启用详细日志"
    )
    
    subparsers = parser.add_subparsers(dest="mode", help="运行模式")
    
    # 回测模式
    backtest_parser = subparsers.add_parser("backtest", help="回测模式")
    backtest_parser.add_argument(
        "--days", "-d",
        type=int,
        default=None,
        help="回测天数"
    )
    backtest_parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="开始日期 (YYYY-MM-DD)"
    )
    backtest_parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="结束日期 (YYYY-MM-DD)"
    )
    backtest_parser.add_argument(
        "--report", "-r",
        type=str,
        default=None,
        help="报告输出路径"
    )
    backtest_parser.add_argument(
        "--monte-carlo", "-mc",
        action="store_true",
        help="运行蒙特卡洛模拟"
    )
    backtest_parser.add_argument(
        "--mc-iterations",
        type=int,
        default=1000,
        help="蒙特卡洛模拟次数"
    )
    backtest_parser.add_argument(
        "--sensitivity", "-s",
        action="store_true",
        help="运行敏感性分析"
    )
    
    # 实盘模式
    live_parser = subparsers.add_parser("live", help="实盘模式")
    live_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="模拟执行，不实际操作"
    )
    
    # 训练模式
    train_parser = subparsers.add_parser("train", help="训练模式")
    train_parser.add_argument(
        "--train-days",
        type=int,
        default=30,
        help="训练数据天数"
    )
    train_parser.add_argument(
        "--save-model",
        type=str,
        default=None,
        help="模型保存路径"
    )
    
    # 仪表板模式
    dashboard_parser = subparsers.add_parser("dashboard", help="仪表板模式")
    dashboard_parser.add_argument(
        "--port", "-p",
        type=int,
        default=8501,
        help="仪表板端口"
    )
    dashboard_parser.add_argument(
        "--theme", "-t",
        type=str,
        default=None,
        choices=["light", "dark"],
        help="仪表板主题"
    )
    
    return parser


def main() -> int:
    """主函数"""
    parser = create_parser()
    args = parser.parse_args()
    
    # 设置日志级别
    if args.verbose:
        logger.remove()
        logger.add(sys.stderr, level="DEBUG")
    
    # 设置日志
    setup_logging(args.config)
    
    # 根据模式执行
    if args.mode == "backtest":
        run_backtest(args)
    elif args.mode == "live":
        run_live(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "dashboard":
        run_dashboard(args)
    else:
        parser.print_help()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
