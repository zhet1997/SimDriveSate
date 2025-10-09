"""
SimDriveSate - 热传导仿真数据生成包

这是一个用于生成电子元件热传导仿真数据的Python包，主要包括：
- layout: 二维布局生成模块
- solver: FEniCSx数值求解模块
- data_generation: 数据集生成模块
- utils: 通用工具模块

作者: wangqineng
"""

__version__ = "1.0.0"
__author__ = "wangqineng"

# 导出主要接口
from . import layout
from . import utils

# 延迟导入，避免依赖问题
try:
    from . import solver
    SOLVER_AVAILABLE = True
except ImportError:
    SOLVER_AVAILABLE = False

try:
    from . import data_generation
    DATA_GENERATION_AVAILABLE = True
except ImportError:
    DATA_GENERATION_AVAILABLE = False

__all__ = [
    "layout",
    "utils",
]

if SOLVER_AVAILABLE:
    __all__.append("solver")

if DATA_GENERATION_AVAILABLE:
    __all__.append("data_generation")

