"""
优化模块

基于pymoo的二维布局优化框架，用于卫星部件布局优化。

主要功能：
- 配置驱动的优化问题定义
- 对称性消解（排序约束）
- 两段式碰撞检测
- 热性能目标评估
- 多目标优化支持

核心类：
- LayoutOptimizer: 高级优化器接口
- LayoutOptimizationProblem: pymoo问题定义
- OptimizationConfig: 优化配置
- ParameterMapper: 参数映射器
- CollisionDetector: 碰撞检测器
- ConstraintEvaluator: 约束评估器
- ObjectiveEvaluator: 目标评估器
"""

from .config import OptimizationConfig, SymmetryRule, ComponentGroup
from .param_mapping import ParameterMapper
from .collision_detector import CollisionDetector, ShapeDistance
from .constraints import ConstraintEvaluator
from .objectives import ObjectiveEvaluator
from .pymoo_problem import LayoutOptimizationProblem
from .optimizer import LayoutOptimizer, OptimizationResult

__version__ = "0.1.0"

__all__ = [
    "OptimizationConfig",
    "SymmetryRule",
    "ComponentGroup",
    "ParameterMapper",
    "CollisionDetector",
    "ShapeDistance",
    "ConstraintEvaluator",
    "ObjectiveEvaluator",
    "LayoutOptimizationProblem",
    "LayoutOptimizer",
    "OptimizationResult",
]

