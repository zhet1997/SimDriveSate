#!/usr/bin/env python3
"""
Streamlit版本卫星组件布局软件启动脚本
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    """启动Streamlit应用"""
    # 获取当前脚本目录
    current_dir = Path(__file__).parent
    main_script = current_dir / "main.py"
    
    # 检查main.py是否存在
    if not main_script.exists():
        print(f"错误: 找不到主脚本 {main_script}")
        return
    
    # 启动Streamlit
    try:
        print("🚀 启动Streamlit卫星组件布局软件...")
        print(f"📁 工作目录: {current_dir}")
        print("🌐 应用将在浏览器中自动打开")
        print("📝 使用 Ctrl+C 停止服务器")
        print("-" * 50)
        
        # 运行streamlit - WSL优化配置
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(main_script),
            "--server.address", "0.0.0.0",  # 绑定到所有网络接口，支持WSL访问
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ], cwd=current_dir)
        
    except KeyboardInterrupt:
        print("\n👋 应用已停止")
    except Exception as e:
        print(f"❌ 启动失败: {str(e)}")

if __name__ == "__main__":
    main()
