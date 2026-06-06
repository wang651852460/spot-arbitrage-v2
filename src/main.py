"""
Spot Arbitrage V2 - 多云Spot实例套利量化策略平台

启动方式：
    python src/main.py

或直接使用streamlit：
    python -m streamlit run src/web_dashboard.py --server.port 8501
"""

import sys
import subprocess
from pathlib import Path


def find_streamlit_python():
    """查找已安装streamlit的Python解释器"""
    import shutil

    # 方案1: 检查当前Python是否可用
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import streamlit; print(streamlit.__version__)"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return sys.executable
    except Exception:
        pass

    # 方案2: 查找VM环境中的Python
    vm_python = Path(r"D:\roaming\trae solo cn\modulardata\ai-agent\vm\tools\python\python.exe")
    if vm_python.exists():
        try:
            result = subprocess.run(
                [str(vm_python), "-c", "import streamlit; print(streamlit.__version__)"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                return str(vm_python)
        except Exception:
            pass

    # 方案3: 使用where查找
    python_exe = shutil.which("python")
    if python_exe:
        try:
            result = subprocess.run(
                [python_exe, "-c", "import streamlit; print(streamlit.__version__)"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                return python_exe
        except Exception:
            pass

    return None


def main():
    """启动Streamlit Web控制台"""
    dashboard_path = Path(__file__).parent / "web_dashboard.py"

    if not dashboard_path.exists():
        print(f"错误: 找不到仪表板文件 {dashboard_path}")
        sys.exit(1)

    # 查找可用的Python解释器
    python_exe = find_streamlit_python()

    if not python_exe:
        print("=" * 60)
        print("错误: 未找到已安装streamlit的Python环境")
        print("=" * 60)
        print()
        print("您的Python版本:", sys.version.split()[0])
        print()
        print("可能的原因:")
        print("  1. Python版本太新（如3.15），缺少预编译的依赖包")
        print("  2. 未安装streamlit")
        print()
        print("解决方案:")
        print("  方案A: 使用已配置好的Python环境")
        print("    python src/main.py")
        print()
        print("  方案B: 降级Python到3.10-3.12稳定版")
        print("    然后从 https://www.lfd.uci.edu/~gohlke/pythonlibs/")
        print("    下载对应版本的numpy wheel手动安装")
        print()
        print("  方案C: 使用conda环境")
        print("    conda create -n spot python=3.11")
        print("    conda activate spot")
        print("    pip install -r requirements.txt")
        print("=" * 60)
        sys.exit(1)

    cmd = [python_exe, "-m", "streamlit", "run", str(dashboard_path),
           "--server.port", "8501", "--server.headless", "true"]

    print("=" * 60)
    print("启动 Spot Arbitrage V2 综合控制台")
    print("=" * 60)
    print(f"Python: {python_exe}")
    print("浏览器访问: http://localhost:8501")
    print("按 Ctrl+C 停止")
    print("=" * 60)
    print()

    try:
        subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
