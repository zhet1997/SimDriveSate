"""
碰撞检测模块

实现两段式碰撞检测：粗检（外接圆）+ 精检（侵入深度计算）。
"""

import numpy as np
from typing import List, Dict, Tuple


class ShapeDistance:
    """
    形状间距离和侵入深度计算工具类
    
    提供各种形状对之间精确的侵入深度计算方法。
    侵入深度定义：两形状重叠部分沿最短分离方向的距离，无重叠则为0。
    
    Attributes:
        tolerance: 数值容差
    """
    
    def __init__(self, tolerance: float = 1e-8):
        """
        初始化形状距离计算器
        
        Args:
            tolerance: 数值容差
        """
        raise NotImplementedError
    
    def rect_rect_penetration(self, comp_a: Dict, comp_b: Dict) -> float:
        """
        计算矩形-矩形侵入深度
        
        Args:
            comp_a: 矩形A字典，包含 center, width, height
            comp_b: 矩形B字典，包含 center, width, height
            
        Returns:
            float: 侵入深度，无重叠返回0
        """
        raise NotImplementedError
    
    def circle_circle_penetration(self, comp_a: Dict, comp_b: Dict) -> float:
        """
        计算圆形-圆形侵入深度
        
        Args:
            comp_a: 圆形A字典，包含 center, radius
            comp_b: 圆形B字典，包含 center, radius
            
        Returns:
            float: 侵入深度，无重叠返回0
        """
        raise NotImplementedError
    
    def capsule_capsule_penetration(self, comp_a: Dict, comp_b: Dict) -> float:
        """
        计算胶囊-胶囊侵入深度
        
        Args:
            comp_a: 胶囊A字典，包含 center, length, width, rotation
            comp_b: 胶囊B字典，包含 center, length, width, rotation
            
        Returns:
            float: 侵入深度，无重叠返回0
        """
        raise NotImplementedError
    
    def rect_circle_penetration(self, rect: Dict, circle: Dict) -> float:
        """
        计算矩形-圆形侵入深度
        
        Args:
            rect: 矩形字典
            circle: 圆形字典
            
        Returns:
            float: 侵入深度，无重叠返回0
        """
        raise NotImplementedError
    
    def rect_capsule_penetration(self, rect: Dict, capsule: Dict) -> float:
        """
        计算矩形-胶囊侵入深度
        
        Args:
            rect: 矩形字典
            capsule: 胶囊字典
            
        Returns:
            float: 侵入深度，无重叠返回0
        """
        raise NotImplementedError
    
    def circle_capsule_penetration(self, circle: Dict, capsule: Dict) -> float:
        """
        计算圆形-胶囊侵入深度
        
        Args:
            circle: 圆形字典
            capsule: 胶囊字典
            
        Returns:
            float: 侵入深度，无重叠返回0
        """
        raise NotImplementedError
    
    def dispatch_penetration(self, comp_a: Dict, comp_b: Dict) -> float:
        """
        根据形状类型自动调度对应的侵入深度计算方法
        
        Args:
            comp_a: 元件A字典
            comp_b: 元件B字典
            
        Returns:
            float: 侵入深度
        """
        raise NotImplementedError


class CollisionDetector:
    """
    两段式碰撞检测器
    
    通过粗检（外接圆AABB）快速排除不相交元件对，
    然后对候选对进行精确的侵入深度计算。
    
    Attributes:
        tolerance: 数值容差
        shape_distance: 形状距离计算器
    """
    
    def __init__(self, tolerance: float = 1e-8):
        """
        初始化碰撞检测器
        
        Args:
            tolerance: 数值容差
        """
        raise NotImplementedError
    
    def detect_collisions(
        self, 
        components: List[Dict]
    ) -> Tuple[float, List[Tuple[int, int, float]]]:
        """
        检测所有元件间的碰撞
        
        Args:
            components: 元件字典列表
            
        Returns:
            Tuple[float, List[Tuple]]: 
                - 总侵入深度（所有碰撞对的侵入深度之和）
                - 碰撞对列表 [(id_a, id_b, penetration), ...]
        """
        raise NotImplementedError
    
    def broad_phase(self, components: List[Dict]) -> List[Tuple[int, int]]:
        """
        粗检阶段：使用外接圆快速过滤
        
        Args:
            components: 元件字典列表
            
        Returns:
            List[Tuple[int, int]]: 可能碰撞的元件对索引列表 [(i, j), ...]
        """
        raise NotImplementedError
    
    def narrow_phase(self, comp_a: Dict, comp_b: Dict) -> float:
        """
        精检阶段：精确计算侵入深度
        
        Args:
            comp_a: 元件A字典
            comp_b: 元件B字典
            
        Returns:
            float: 侵入深度
        """
        raise NotImplementedError


def compute_bounding_circle(component: Dict) -> Tuple[float, float, float]:
    """
    计算元件的外接圆
    
    Args:
        component: 元件字典
        
    Returns:
        Tuple[float, float, float]: (中心x, 中心y, 半径)
    """
    raise NotImplementedError

