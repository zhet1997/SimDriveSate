"""
统一计算服务基类
所有后端计算服务的基础接口
"""

from typing import List, Dict, Tuple, Any
import numpy as np
from enum import Enum


class FieldType(Enum):
    """物理场类型枚举"""
    TEMPERATURE = "temperature"  # 温度场
    STRESS = "stress"            # 应力场
    SDF = "sdf"                  # 有符号距离场
    DISPLACEMENT = "displacement" # 位移场
    VORONOI = "voronoi"          # 泰森多边形
    CUSTOM = "custom"            # 自定义场


class ComputationService:
    """计算服务基类 - 简单实用的统一接口"""
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                **kwargs) -> Dict[str, Any]:
        """
        统一计算接口
        
        Args:
            json_components: JSON格式组件数据列表
            grid_shape: 网格形状 (height, width)
            **kwargs: 服务特定参数
            
        Returns:
            {
                "data": np.ndarray,          # 主要计算结果
                "metadata": Dict,            # 元数据信息
                "computation_time": float,   # 计算耗时（秒）
                "success": bool,             # 是否成功
                "error": str or None         # 错误信息
            }
        """
        raise NotImplementedError("子类必须实现compute方法")
    
    def get_service_info(self) -> Dict[str, Any]:
        """获取服务信息"""
        return {
            "name": self.__class__.__name__,
            "description": self.__doc__ or "无描述"
        }
    
    def validate_input(self, json_components: List[Dict[str, Any]], 
                      grid_shape: Tuple[int, int]) -> Tuple[bool, str]:
        """
        验证输入数据的基本格式
        子类可以重写此方法添加特定验证
        """
        # 基本验证
        if not isinstance(json_components, list):
            return False, "json_components必须是列表类型"
        
        if not isinstance(grid_shape, (list, tuple)) or len(grid_shape) != 2:
            return False, "grid_shape必须是包含2个元素的元组或列表"
        
        if not all(isinstance(x, int) and x > 0 for x in grid_shape):
            return False, "grid_shape元素必须是正整数"
        
        # 验证组件数据基本结构
        for i, comp in enumerate(json_components):
            if not isinstance(comp, dict):
                return False, f"组件 {i} 必须是字典类型"
            
            # 检查基本必需字段 - 支持type或shape字段（外部接口兼容）
            if "type" not in comp and "shape" not in comp:
                return False, f"组件 {i} 缺少type或shape字段"
            
            if "center" not in comp:
                return False, f"组件 {i} 缺少center字段"
        
        return True, "输入验证通过"
