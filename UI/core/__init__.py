"""
核心架构模块
"""

from core.interfaces import ComputationBackend

# MainWindow由于依赖PyQt6，需要时再导入
# from main_window import MainWindow

__all__ = ['ComputationBackend']
