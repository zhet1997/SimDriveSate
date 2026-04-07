"""
求解器模块接口定义

定义求解器相关的数据结构和接口
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
import json
import numpy as np


@dataclass
class HeatSource:
    """热源定义"""
    id: int
    shape: str  # "rect", "circle", "capsule"
    center: Tuple[float, float]
    power: float  # 功率密度 (W/m²) - 从JSON加载时，JSON中已预先计算
    
    # 矩形参数
    width: Optional[float] = None
    height: Optional[float] = None
    
    # 圆形参数
    radius: Optional[float] = None
    
    # 胶囊参数
    length: Optional[float] = None
    rotation: Optional[int] = None  # 0: 横向, 90: 纵向
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = {
            "id": self.id,
            "shape": self.shape,
            "center": list(self.center),
            "power": self.power
        }
        
        if self.width is not None:
            data["width"] = self.width
        if self.height is not None:
            data["height"] = self.height
        if self.radius is not None:
            data["radius"] = self.radius
        if self.length is not None:
            data["length"] = self.length
        if self.rotation is not None:
            data["rotation"] = self.rotation
            
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HeatSource':
        """从字典创建"""
        return cls(
            id=data["id"],
            shape=data["shape"],
            center=tuple(data["center"]),
            power=data["power"],
            width=data.get("width"),
            height=data.get("height"),
            radius=data.get("radius"),
            length=data.get("length"),
            rotation=data.get("rotation")
        )


@dataclass
class BoundaryCondition:
    """边界条件定义"""
    endpoints: Tuple[Tuple[float, float], Tuple[float, float]]
    temperature: float = 298.0  # 边界温度 (K)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "endpoints": [list(ep) for ep in self.endpoints],
            "temperature": self.temperature
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BoundaryCondition':
        """从字典创建"""
        return cls(
            endpoints=(tuple(data["endpoints"][0]), tuple(data["endpoints"][1])),
            temperature=data.get("temperature", 298.0)
        )


@dataclass
class SolverConfig:
    """求解器配置"""
    layout_domain: Tuple[float, float]  # 布局域尺寸 (width, height)
    mesh_size: Tuple[int, int]          # 网格尺寸 (nx, ny)
    boundary_temperature: float = 298.0  # 边界温度 (K)
    thermal_conductivity: float = 1.0    # 导热系数 (W/(m·K))
    tolerance: float = 1e-8              # 数值容差
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "layout_domain": list(self.layout_domain),
            "mesh_size": list(self.mesh_size),
            "boundary_temperature": self.boundary_temperature,
            "thermal_conductivity": self.thermal_conductivity,
            "tolerance": self.tolerance
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SolverConfig':
        """从字典创建"""
        # 确保tuple类型正确转换
        data_copy = data.copy()
        if 'layout_domain' in data_copy:
            data_copy['layout_domain'] = tuple(data_copy['layout_domain'])
        if 'mesh_size' in data_copy:
            data_copy['mesh_size'] = tuple(data_copy['mesh_size'])
        return cls(**data_copy)
    
    def to_json(self, file_path: str) -> None:
        """保存到JSON文件"""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_json(cls, file_path: str) -> 'SolverConfig':
        """从JSON文件加载"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class SolverResult:
    """求解结果"""
    success: bool
    temperature_field: Optional[np.ndarray] = None
    source_matrix: Optional[np.ndarray] = None
    function_space: Optional[Any] = None
    max_temperature: Optional[float] = None
    min_temperature: Optional[float] = None
    average_temperature: Optional[float] = None
    message: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = {
            "success": self.success,
            "message": self.message,
            "max_temperature": self.max_temperature,
            "min_temperature": self.min_temperature,
            "average_temperature": self.average_temperature
        }
        
        # 温度场数据（如果存在）
        if self.temperature_field is not None:
            data["temperature_field"] = self.temperature_field.tolist()
        
        # 热源矩阵数据（如果存在）
        if self.source_matrix is not None:
            data["source_matrix"] = self.source_matrix.tolist()
            
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SolverResult':
        """从字典创建"""
        result = cls(
            success=data["success"],
            message=data.get("message", ""),
            max_temperature=data.get("max_temperature"),
            min_temperature=data.get("min_temperature"),
            average_temperature=data.get("average_temperature")
        )
        
        # 恢复numpy数组
        if "temperature_field" in data:
            result.temperature_field = np.array(data["temperature_field"])
        if "source_matrix" in data:
            result.source_matrix = np.array(data["source_matrix"])
            
        return result
    
    def to_json(self, file_path: str) -> None:
        """保存到JSON文件"""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_json(cls, file_path: str) -> 'SolverResult':
        """从JSON文件加载"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def calculate_statistics(self) -> None:
        """计算温度场统计信息"""
        if self.temperature_field is not None:
            self.max_temperature = float(np.max(self.temperature_field))
            self.min_temperature = float(np.min(self.temperature_field))
            self.average_temperature = float(np.mean(self.temperature_field))
