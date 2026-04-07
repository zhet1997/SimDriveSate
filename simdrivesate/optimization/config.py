"""
优化配置模块

定义优化问题的配置数据结构，包括算法参数、元件组定义、对称性规则等。
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any, Union
import yaml


@dataclass
class SymmetryRule:
    """
    对称性规则定义
    
    用于消解可互换元件导致的解对称性，通过强制排序约束减少搜索空间。
    
    Attributes:
        group_id: 元件组ID
        sort_by: 排序维度，'x' 或 'y'
        direction: 排序方向，'ascending' 或 'descending'
    """
    group_id: str
    sort_by: str  # 'x' or 'y'
    direction: str = 'ascending'  # 'ascending' or 'descending'
    
    def validate(self) -> Tuple[bool, str]:
        """
        验证规则有效性
        
        Returns:
            Tuple[bool, str]: (是否有效, 错误信息)
        """
        raise NotImplementedError


@dataclass
class ComponentGroup:
    """
    元件组配置
    
    定义一组具有相同或相似特性的元件，支持参数范围定义。
    
    Attributes:
        group_id: 组唯一标识符
        count: 元件数量
        shape: 形状类型 ('rect', 'circle', 'capsule')
        power: 功率范围 [min, max] 或固定值
        width: 宽度范围 [min, max] 或固定值（矩形/胶囊）
        height: 高度范围 [min, max] 或固定值（矩形）
        radius: 半径范围 [min, max] 或固定值（圆形）
        length: 长度范围 [min, max] 或固定值（胶囊）
        rotation: 旋转角度（固定值，不支持优化）
    """
    group_id: str
    count: int
    shape: str
    power: Union[float, List[float]]
    width: Optional[Union[float, List[float]]] = None
    height: Optional[Union[float, List[float]]] = None
    radius: Optional[Union[float, List[float]]] = None
    length: Optional[Union[float, List[float]]] = None
    rotation: Optional[int] = None
    
    def is_parameter_variable(self, param_name: str) -> bool:
        """
        判断参数是否可变
        
        Args:
            param_name: 参数名称
            
        Returns:
            bool: 是否为可变参数（配置为范围）
        """
        raise NotImplementedError
    
    def get_parameter_bounds(self, param_name: str) -> Optional[Tuple[float, float]]:
        """
        获取参数边界
        
        Args:
            param_name: 参数名称
            
        Returns:
            Optional[Tuple[float, float]]: (下界, 上界)，固定参数返回None
        """
        raise NotImplementedError


@dataclass
class OptimizationConfig:
    """
    优化配置类
    
    完整定义优化问题的所有配置参数。
    
    Attributes:
        algorithm: 算法名称 ('NSGA2', 'NSGA3', 等)
        population_size: 种群大小
        n_generations: 迭代代数
        seed: 随机种子
        layout_domain: 布局域尺寸 (width, height)
        mesh_size: 网格尺寸 (nx, ny)
        component_groups: 元件组列表
        symmetry_rules: 对称性规则列表
        cooling_lines: 冷却线配置
        solver_config: 求解器配置
        objectives: 目标函数配置
        constraint_penalties: 约束惩罚权重
        output_config: 输出配置
    """
    algorithm: str
    population_size: int
    n_generations: int
    seed: int
    layout_domain: Tuple[float, float]
    mesh_size: Tuple[int, int]
    component_groups: List[ComponentGroup]
    symmetry_rules: List[SymmetryRule] = field(default_factory=list)
    cooling_lines: List[Dict[str, Any]] = field(default_factory=list)
    solver_config: Dict[str, Any] = field(default_factory=dict)
    objectives: List[Dict[str, str]] = field(default_factory=list)
    constraint_penalties: Dict[str, float] = field(default_factory=dict)
    output_config: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, filepath: str) -> 'OptimizationConfig':
        """
        从YAML文件加载配置
        
        Args:
            filepath: YAML配置文件路径
            
        Returns:
            OptimizationConfig: 配置对象
        """
        raise NotImplementedError
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典
        
        Returns:
            Dict[str, Any]: 配置字典
        """
        raise NotImplementedError
    
    def validate(self) -> Tuple[bool, str]:
        """
        验证配置有效性
        
        Returns:
            Tuple[bool, str]: (是否有效, 错误信息)
        """
        raise NotImplementedError
    
    def get_symmetry_rule_for_group(self, group_id: str) -> Optional[SymmetryRule]:
        """
        获取指定元件组的对称性规则
        
        Args:
            group_id: 元件组ID
            
        Returns:
            Optional[SymmetryRule]: 对称性规则，不存在返回None
        """
        raise NotImplementedError

