#!/usr/bin/env python3
"""
项目启动脚本 - 重组后的入口点
"""

import sys
from pathlib import Path

# 添加UI目录到Python路径
ui_dir = Path(__file__).parent
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

# 导入并运行主程序
from app.main_entry import main

if __name__ == "__main__":
    main()
