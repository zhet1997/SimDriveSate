"""
优化器接口模块

提供高级优化器接口，封装完整的优化流程。
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import numpy as np
from pathlib import Path

from .config import OptimizationConfig
from .param_mapping import ParameterMapper
from .collision_detector import CollisionDetector
from .constraints import ConstraintEvaluator
from .objectives import ObjectiveEvaluator
from .pymoo_problem import LayoutOptimizationProblem


@dataclass
class OptimizationResult:
    """
    优化结果容器
    
    存储优化过程和最终结果的所有信息。
    
    Attributes:
        success: 优化是否成功完成
        best_design_vector: 最优设计向量
        best_components: 最优布局的元件列表
        best_objectives: 最优目标值
        pareto_front: 帕累托前沿（多目标）
        convergence_history: 收敛历史
        statistics: 统计信息
        message: 状态消息
    """
    success: bool
    best_design_vector: Optional[np.ndarray] = None
    best_components: Optional[List[Dict]] = None
    best_objectives: Optional[Dict[str, float]] = None
    pareto_front: Optional[np.ndarray] = None
    convergence_history: Dict[str, List] = field(default_factory=dict)
    statistics: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            Dict[str, Any]: 结果字典
        """
        raise NotImplementedError
    
    def to_json(self, filepath: str) -> None:
        """
        保存为JSON文件
        
        Args:
            filepath: 输出文件路径
        """
        raise NotImplementedError
    
    def get_best_solution(self) -> Dict[str, Any]:
        """
        获取最优解
        
        Returns:
            Dict[str, Any]: 最优解字典，包含设计向量、元件、目标值
        """
        raise NotImplementedError


class LayoutOptimizer:
    """
    布局优化器
    
    高级接口，从配置文件自动构建优化问题并执行优化。
    
    Attributes:
        config: 优化配置对象
        problem: pymoo问题实例
        algorithm: pymoo算法实例
        result: 优化结果
    """
    
    def __init__(self, config_path: str):
        """
        从配置文件初始化优化器
        
        Args:
            config_path: YAML配置文件路径
        """
        raise NotImplementedError
    
    def setup(self) -> None:
        """
        设置优化问题和算法
        
        根据配置构建所有必要的模块（映射器、检测器、评估器等），
        并创建pymoo问题和算法实例。
        """
        raise NotImplementedError
    
    def run(self) -> OptimizationResult:
        """
        执行优化
        
        运行优化算法直到终止条件满足。
        
        Returns:
            OptimizationResult: 优化结果对象
        """
        raise NotImplementedError
    
    def save_result(self, output_dir: str) -> None:
        """
        保存优化结果
        
        保存最优布局的sample_define.json、收敛曲线图、统计信息等。
        
        Args:
            output_dir: 输出目录路径
        """
        raise NotImplementedError
    
    def _create_algorithm(self):
        """
        创建pymoo算法实例
        
        根据配置选择算法（NSGA2, NSGA3等）并设置参数。
        
        Returns:
            pymoo算法实例
        """
        raise NotImplementedError
    
    def _extract_result(self, res) -> OptimizationResult:
        """
        从pymoo结果对象提取优化结果
        
        Args:
            res: pymoo优化结果对象
            
        Returns:
            OptimizationResult: 优化结果容器
        """
        raise NotImplementedError

