"""
SimDriveSate 数值计算模块

提供基于FEniCSx的有限元求解器，用于热传导方程的数值求解。

主要功能：
- 热传导方程求解
- 多种边界条件支持
- 热源分布处理
- 温度场可视化
- JSON接口支持

核心类：
- SolverConfig: 求解器配置
- SolverResult: 求解结果
- FenicsxSolver: 核心求解器
- TemperatureFieldSolver: 高级求解器接口
"""

from .interfaces import SolverConfig, SolverResult, HeatSource, BoundaryCondition
from .fenicsx_solver import FenicsxSolver
from .temperature_solver import TemperatureFieldSolver, solve_from_definition_file

__all__ = [
    'SolverConfig',
    'SolverResult', 
    'HeatSource',
    'BoundaryCondition',
    'FenicsxSolver',
    'TemperatureFieldSolver',
    'solve_from_definition_file'
]

__version__ = '1.0.0'
