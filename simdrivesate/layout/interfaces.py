"""
布局模块接口定义

定义布局生成的标准接口、配置类和结果类
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field, asdict
import json


@dataclass
class LayoutConfig:
    """布局配置类"""
    layout_domain: Tuple[float, float]  # 布局域尺寸 (width, height) [m]
    mesh_size: Tuple[int, int]  # 网格尺寸 (N, M)
    tolerance: float = 1e-8  # 数值容差
    max_sampling_attempts: int = 500  # 最大采样尝试次数
    require_all_components: bool = False  # 是否要求所有元件都必须布局成功
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return asdict(self)
    
    def to_json(self, filepath: str) -> None:
        """保存为JSON文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: dict) -> 'LayoutConfig':
        """从字典创建"""
        # 确保tuple类型正确转换
        data_copy = data.copy()
        if 'layout_domain' in data_copy:
            data_copy['layout_domain'] = tuple(data_copy['layout_domain'])
        if 'mesh_size' in data_copy:
            data_copy['mesh_size'] = tuple(data_copy['mesh_size'])
        return cls(**data_copy)
    
    @classmethod
    def from_json(cls, filepath: str) -> 'LayoutConfig':
        """从JSON文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class ComponentSpec:
    """元件规格定义"""
    id: int
    shape: str  # 'rect', 'circle', 'capsule'
    power: float  # 功率密度 [W/m²] - 在生成时由总功率除以面积计算得出
    total_power: float  # 总功率 [W] - 随机生成的原始值
    area: float  # 面积 [m²] - 由几何参数计算得出
    
    # 形状特定参数（可选）
    width: Optional[float] = None  # 矩形/胶囊宽度
    height: Optional[float] = None  # 矩形高度
    radius: Optional[float] = None  # 圆形半径
    length: Optional[float] = None  # 胶囊长度
    rotation: Optional[int] = None  # 胶囊旋转角度 (0 或 90)
    
    # 布局后的中心坐标（初始为None）
    center: Optional[Tuple[float, float]] = None
    
    def to_dict(self) -> dict:
        """转换为字典，过滤None值"""
        data = asdict(self)
        return {k: v for k, v in data.items() if v is not None}


@dataclass
class LayoutResult:
    """布局结果类"""
    success: bool  # 布局是否成功
    components: List[ComponentSpec]  # 已放置的元件列表
    layout_domain: Tuple[float, float]  # 布局域尺寸
    mesh_size: Tuple[int, int]  # 网格尺寸
    all_placed: bool = False  # 是否所有元件都成功放置
    total_components: int = 0  # 总元件数
    placed_components: int = 0  # 成功放置的元件数
    message: str = ""  # 状态消息
    
    def __post_init__(self):
        """计算统计信息"""
        self.total_components = len(self.components)
        self.placed_components = len([c for c in self.components if c.center is not None])
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "success": self.success,
            "components": [comp.to_dict() for comp in self.components],
            "layout_domain": self.layout_domain,
            "mesh_size": self.mesh_size,
            "all_placed": self.all_placed,
            "total_components": self.total_components,
            "placed_components": self.placed_components,
            "message": self.message
        }
    
    def to_json(self, filepath: str) -> None:
        """保存为JSON文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: dict) -> 'LayoutResult':
        """从字典创建"""
        components = [ComponentSpec(**comp) for comp in data['components']]
        return cls(
            success=data['success'],
            components=components,
            layout_domain=tuple(data['layout_domain']),
            mesh_size=tuple(data['mesh_size']),
            message=data.get('message', '')
        )
    
    @classmethod
    def from_json(cls, filepath: str) -> 'LayoutResult':
        """从JSON文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


class LayoutInterface(ABC):
    """布局算法接口基类"""
    
    def __init__(self, config: LayoutConfig):
        """
        初始化布局算法
        
        Args:
            config: 布局配置对象
        """
        self.config = config
    
    @abstractmethod
    def layout(self, components: List[Dict]) -> LayoutResult:
        """
        执行布局算法
        
        Args:
            components: 元件列表，每个元件是一个字典
        
        Returns:
            LayoutResult: 布局结果对象
        """
        pass
    
    @abstractmethod
    def validate_components(self, components: List[Dict]) -> bool:
        """
        验证元件规格是否合法
        
        Args:
            components: 元件列表
        
        Returns:
            bool: 验证是否通过
        """
        pass
    
    def layout_from_json(self, components_json: str) -> LayoutResult:
        """
        从JSON文件读取元件并执行布局
        
        Args:
            components_json: JSON文件路径
        
        Returns:
            LayoutResult: 布局结果对象
        """
        with open(components_json, 'r', encoding='utf-8') as f:
            components = json.load(f)
        return self.layout(components)
    
    def layout_to_json(self, components: List[Dict], output_json: str) -> None:
        """
        执行布局并将结果保存为JSON文件
        
        Args:
            components: 元件列表
            output_json: 输出JSON文件路径
        """
        result = self.layout(components)
        result.to_json(output_json)

