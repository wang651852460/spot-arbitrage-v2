"""
Web回测服务器 - 提供HTTP API和静态页面服务
支持在浏览器中进行回测配置和执行
"""

import json
import sys
import os
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse
import urllib.request

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import ConfigManager
from backtester import Backtester

# 存储进行中的回测任务
backtest_tasks: Dict[str, Dict[str, Any]] = {}


class BacktestHandler(BaseHTTPRequestHandler):
    """HTTP请求处理器"""

    def log_message(self, format, *args):
        """覆盖日志输出"""
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {args[0]}")

    def do_GET(self):
        """处理GET请求"""
        parsed_path = urllib.parse.urlparse(self.path)
        path = parsed_path.path

        if path == "/" or path == "/index.html":
            self._serve_index_html()
        elif path == "/api/status":
            self._serve_status()
        elif path.startswith("/api/task/"):
            task_id = path.split("/")[-1]
            self._serve_task_status(task_id)
        elif path == "/api/config":
            self._serve_config()
        else:
            self._send_404()

    def do_POST(self):
        """处理POST请求"""
        parsed_path = urllib.parse.urlparse(self.path)
        path = parsed_path.path

        if path == "/api/backtest":
            self._handle_backtest()
        else:
            self._send_404()

    def do_OPTIONS(self):
        """处理OPTIONS请求（CORS预检）"""
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()

    def _set_cors_headers(self):
        """设置CORS头"""
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Type", "application/json; charset=utf-8")

    def _serve_index_html(self):
        """提供主页面"""
        html_path = Path(__file__).parent / "web_backtest.html"
        if html_path.exists():
            with open(html_path, 'r', encoding='utf-8') as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(content.encode('utf-8'))
        else:
            self._send_404()

    def _serve_status(self):
        """提供服务器状态"""
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()
        response = {
            "status": "running",
            "tasks": len(backtest_tasks),
            "completed": sum(1 for t in backtest_tasks.values() if t.get("status") == "completed"),
            "running": sum(1 for t in backtest_tasks.values() if t.get("status") == "running")
        }
        self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))

    def _serve_task_status(self, task_id: str):
        """提供任务状态"""
        if task_id not in backtest_tasks:
            self._send_404()
            return

        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps(backtest_tasks[task_id], ensure_ascii=False).encode('utf-8'))

    def _serve_config(self):
        """提供默认配置信息"""
        config_manager = ConfigManager()
        config = config_manager.get_config()

        # 获取阿里云实例列表
        from config import CloudProvider
        alibaba_instances = [
            {"name": inst.name, "type": inst.instance_type.value, "vcpus": inst.vcpus, "memory": inst.memory_gb}
            for inst in config.instances if inst.provider == CloudProvider.ALIBABA
        ]

        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()
        response = {
            "default_initial_capital": config.backtest.initial_capital,
            "alibaba_instances": alibaba_instances,
            "alibaba_regions": config.alibaba.regions,
            "default_days": 7
        }
        self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))

    def _handle_backtest(self):
        """处理回测请求"""
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length).decode('utf-8')

        try:
            params = json.loads(post_data)
        except json.JSONDecodeError:
            self._send_error(400, "Invalid JSON")
            return

        # 生成任务ID
        task_id = str(uuid.uuid4())[:8]

        # 创建任务记录
        backtest_tasks[task_id] = {
            "task_id": task_id,
            "status": "running",
            "params": params,
            "start_time": datetime.now().isoformat(),
            "result": None,
            "error": None
        }

        # 在后台线程中运行回测
        thread = threading.Thread(
            target=self._run_backtest_task,
            args=(task_id, params)
        )
        thread.daemon = True
        thread.start()

        # 立即返回任务ID
        self.send_response(202)
        self._set_cors_headers()
        self.end_headers()
        response = {
            "task_id": task_id,
            "status": "running",
            "message": "回测任务已启动"
        }
        self.wfile.write(json.dumps(response, ensure_ascii=False).encode('utf-8'))

    def _run_backtest_task(self, task_id: str, params: Dict[str, Any]):
        """在后台运行回测"""
        try:
            # 解析参数
            days = params.get("days", 7)
            start_date_str = params.get("start_date")
            end_date_str = params.get("end_date")
            initial_capital = params.get("initial_capital", 10000.0)
            provider = params.get("provider", "alibaba")
            instance_types = params.get("instance_types", [])

            # 设置日期
            if start_date_str and end_date_str:
                start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
                end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
            else:
                end_date = datetime.now()
                start_date = end_date - timedelta(days=days)

            # 创建临时配置
            config_manager = ConfigManager()
            config = config_manager.get_config()
            config.backtest.initial_capital = initial_capital

            # 如果只选择特定云提供商，禁用其他
            if provider == "alibaba":
                config.aws.enabled = False
                config.azure.enabled = False
                config.gcp.enabled = False
                config.alibaba.enabled = True
            elif provider == "aws":
                config.aws.enabled = True
                config.azure.enabled = False
                config.gcp.enabled = False
                config.alibaba.enabled = False
            elif provider == "all":
                config.aws.enabled = True
                config.azure.enabled = True
                config.gcp.enabled = True
                config.alibaba.enabled = True

            # 运行回测
            backtester = Backtester(config_manager)
            result = backtester.run_backtest(start_date, end_date)

            # 生成报告
            report_path = f"results/backtest_report_{task_id}.html"
            backtester.generate_report(result, report_path)

            # 更新任务状态
            backtest_tasks[task_id]["status"] = "completed"
            backtest_tasks[task_id]["end_time"] = datetime.now().isoformat()
            backtest_tasks[task_id]["result"] = {
                "start_date": result.start_date.strftime("%Y-%m-%d"),
                "end_date": result.end_date.strftime("%Y-%m-%d"),
                "initial_capital": result.initial_capital,
                "final_capital": round(result.final_capital, 2),
                "total_return_pct": round(result.total_return_pct, 2),
                "annualized_return": round(result.annualized_return, 2),
                "max_drawdown": round(result.max_drawdown, 2),
                "sharpe_ratio": round(result.sharpe_ratio, 2),
                "volatility": round(result.volatility, 2),
                "win_rate": round(result.win_rate * 100, 2),
                "profit_factor": round(result.profit_factor, 2),
                "num_trades": result.num_trades,
                "metrics": {k: round(v, 2) if isinstance(v, float) else v for k, v in result.metrics.items()},
                "report_path": report_path
            }

        except Exception as e:
            backtest_tasks[task_id]["status"] = "failed"
            backtest_tasks[task_id]["error"] = str(e)
            backtest_tasks[task_id]["end_time"] = datetime.now().isoformat()
            print(f"回测任务 {task_id} 失败: {e}")

    def _send_error(self, code: int, message: str):
        """发送错误响应"""
        self.send_response(code)
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({"error": message}, ensure_ascii=False).encode('utf-8'))

    def _send_404(self):
        """发送404响应"""
        self.send_response(404)
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({"error": "Not found"}, ensure_ascii=False).encode('utf-8'))


def run_server(port: int = 8080):
    """运行Web服务器"""
    server = HTTPServer(("0.0.0.0", port), BacktestHandler)
    print(f"=" * 50)
    print(f"Web回测服务器已启动")
    print(f"访问地址: http://localhost:{port}")
    print(f"按 Ctrl+C 停止")
    print(f"=" * 50)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")
        server.shutdown()


if __name__ == "__main__":
    port = int(os.getenv("BACKTEST_WEB_PORT", "8080"))
    run_server(port)
