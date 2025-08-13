#!/usr/bin/env python3
"""
项目启动脚本 - 重组后的入口点
"""

import sys
from pathlib import Path
import sys
import os
from PyQt6.QtWidgets import QApplication
from core.main_window import MainWindow
from ui.common import setup_application_font

# 添加UI目录到Python路径
ui_dir = Path(__file__).parent
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

def main():
    """主函数，启动应用程序"""
    os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '1'
    os.environ['QT_SCALE_FACTOR'] = '1'
    os.environ['QT_LOGGING_RULES'] = 'qt.qpa.wayland.debug=false'
    os.environ['QT_QPA_PLATFORM'] = 'wayland' 
    app = QApplication(sys.argv)
        
    # 设置应用程序字体
    font = setup_application_font()
    app.setFont(font)
    
    # 创建并显示主窗口
    window = MainWindow()
    window.show()
    
    # 运行应用程序
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
