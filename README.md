# Spot Arbitrage V2

算力资源调度与云成本优化量化模型 - 增强版

## 功能特性

- **多云支持**: AWS EC2 Spot / Azure Spot VM / GCP Spot VM
- **价格预测**: RandomForest + XGBoost + LSTM 神经网络
- **中断分析**: Kaplan-Meier 生存分析 + Cox 比例风险模型
- **调度优化**: 线性规划 + 遗传算法
- **风险管理**: 仓位控制 + 止损机制 + VaR 计算
- **可视化**: matplotlib + Plotly + Streamlit Web 仪表板
- **回测系统**: 基础回测 + 蒙特卡洛模拟 + 敏感性分析

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行回测

```bash
python src/main.py backtest --days 30 --report results/backtest.html
```

### 训练模型

```bash
python src/main.py train --train-days 60 --save-model models/
```

### 启动 Web 仪表板

```bash
python src/main.py dashboard
```

### 运行实盘（模拟模式）

```bash
python src/main.py live --dry-run
```

## 项目结构

```
spot_arbitrage_v2/
├── src/                      # 源代码目录
│   ├── config.py            # 配置管理
│   ├── data_collector.py    # 数据采集
│   ├── price_predictor.py   # 价格预测
│   ├── interruption_analyzer.py  # 中断分析
│   ├── task_scheduler.py    # 任务调度
│   ├── risk_manager.py      # 风险管理
│   ├── executor.py          # 执行引擎
│   ├── visualization.py     # 可视化
│   ├── web_dashboard.py    # Web 仪表板
│   ├── backtester.py       # 回测系统
│   └── main.py             # 主程序
├── config/                   # 配置文件
├── tests/                    # 单元测试
├── requirements.txt         # 依赖列表
└── README.md               # 本文件
```

## 许可证

MIT License
