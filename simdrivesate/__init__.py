"""
SimDriveSate - 热传导仿真数据生成包

这是一个用于生成电子元件热传导仿真数据的Python包，主要包括：
- layout: 二维布局生成模块
- solver: FEniCSx数值求解模块（待添加）
- data_generation: 数据集生成模块（待添加）
- utils: 通用工具模块

作者: wangqineng
"""

__version__ = "1.0.0"
__author__ = "wangqineng"

# 导出主要接口
from . import layout
from . import utils

__all__ = [
    "layout",
    "utils",
]

