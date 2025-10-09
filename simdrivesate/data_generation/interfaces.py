"""
数据生成模块接口定义

定义数据生成过程中的数据结构和配置接口
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any, Optional
import json
import yaml
from enum import Enum


class GenerationStage(Enum):
    """数据生成阶段枚举"""
    LAYOUT = "layout"           # 阶段1：布局生成
    TEMPERATURE = "temperature" # 阶段2：温度场计算
    POSTPROCESS = "postprocess" # 阶段3：后处理和可视化


@dataclass
class PowerRange:
    """功率区间配置"""
    min: float
    max: float
    step: float = 1.0
    distribution: str = "discrete_uniform"  # discrete_uniform, uniform, normal
    weight: float = 1.0
    is_high_power: bool = False


@dataclass
class ComponentNumRange:
    """元件数量范围配置"""
    min: int
    max: int
    step: int = 1
    samples_per_num: int = 10


@dataclass
class DecimalPrecision:
    """小数精度配置"""
    coordinates: int = 3
    dimensions: int = 3
    power: int = 2
    temperature: int = 2
    cooling_temperature: int = 2
    material_kappa: int = 3
    cooling_line_length: int = 2
    component_dimensions: int = 3
    power_values: int = 2
    power_values_continuous: int = 2


@dataclass
class ComponentConfig:
    """元件配置"""
    # 元件形状配置
    shapes: List[str] = field(default_factory=lambda: ["rect", "circle", "capsule"])
    shape_probs: List[float] = field(default_factory=lambda: [0.55, 0.15, 0.3])
    
    # 矩形元件配置
    rect_width_range: Tuple[float, float] = (0.05, 0.3)
    rect_height_range: Tuple[float, float] = (0.05, 0.3)
    
    # 圆形元件配置
    circle_radius_range: Tuple[float, float] = (0.025, 0.15)
    
    # 胶囊元件配置
    capsule_length_range: Tuple[float, float] = (0.15, 0.3)
    capsule_width_range: Tuple[float, float] = (0.025, 0.1)
    
    # 功率配置（支持复杂区间）
    power_ranges: List[PowerRange] = field(default_factory=lambda: [
        PowerRange(min=5.0, max=20.0, step=1.0, distribution="discrete_uniform", weight=0.9, is_high_power=False),
        PowerRange(min=30.0, max=50.0, step=1.0, distribution="discrete_uniform", weight=0.1, is_high_power=True)
    ])
    force_power_proportion: bool = True
    
    # 元件数量配置
    num_components_range: ComponentNumRange = field(default_factory=lambda: ComponentNumRange(min=10, max=20, step=1, samples_per_num=10))
    
    # 布局配置
    max_sampling_attempts: int = 500
    tolerance: float = 1e-8
    distribution: str = "uniform"
    
    # 面积占比配置
    area_ratio_range: Tuple[float, float] = (0.4, 0.5)
    area_ratio_step: float = 0.005


@dataclass
class DomainConfig:
    """布局域配置"""
    # 布局域尺寸配置
    min: float = 0.5  # 布局域最小尺寸 [m]
    max: float = 2.0  # 布局域最大尺寸 [m]
    step: float = 0.01  # 尺寸间隔 [m]
    distribution: str = "discrete_uniform"  # 离散均匀分布
    
    # 面积占比配置
    area_ratio_range: Tuple[float, float] = (0.4, 0.5)  # 元件面积占比范围
    area_ratio_step: float = 0.005  # 面积占比步长


@dataclass
class CoolingConfig:
    """散热配置"""
    # 散热线数量配置
    min_num: int = 2
    max_num: int = 2
    edges: List[str] = field(default_factory=lambda: ["bottom", "top", "left", "right"])
    length_range: Tuple[float, float] = (0.05, 0.3)  # 散热口长度范围 [m]
    distribution: str = "uniform"
    overlap_threshold: float = 0.001
    max_attempts: int = 10


@dataclass
class SolverConfig:
    """求解器配置"""
    # 网格配置
    mesh_size: Tuple[int, int] = (256, 256)
    
    # 边界温度配置
    boundary_temperature_range: Tuple[float, float] = (260.0, 290.0)
    
    # 材料导热系数配置
    thermal_conductivity_range: Tuple[float, float] = (1.0, 3.0)
    thermal_conductivity_distribution: str = "truncated_normal"
    
    # 数值计算配置
    numerical_tolerance: float = 1e-8


@dataclass
class DataGenerationConfig:
    """数据生成配置"""
    # 基本配置
    num_samples: int = 100
    output_dir: str = "./heat_dataset_new_new"
    save_root: str = "./heat_dataset_new_new"  # 兼容YAML配置
    
    # 各阶段配置
    component: ComponentConfig = field(default_factory=ComponentConfig)
    domain: DomainConfig = field(default_factory=DomainConfig)
    cooling: CoolingConfig = field(default_factory=CoolingConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    
    # 并行处理配置
    num_processes: Optional[int] = None  # None表示自动检测
    max_processes: int = 16  # 最大进程数限制
    
    # 阶段控制
    enabled_stages: List[GenerationStage] = field(
        default_factory=lambda: [GenerationStage.LAYOUT, GenerationStage.TEMPERATURE, GenerationStage.POSTPROCESS]
    )
    
    # 精度配置
    decimal_precision: DecimalPrecision = field(default_factory=DecimalPrecision)
    
    # 单位配置
    units: Dict[str, str] = field(default_factory=lambda: {
        "length": "m",
        "temperature": "K", 
        "total_power": "W",
        "area_power": "W/m²",
        "thermal_conductivity": "W/(m·K)"
    })
    
    # 边界条件配置
    boundary_conditions: List[Any] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        data = {}
        for key, value in self.__dict__.items():
            if isinstance(value, ComponentConfig):
                comp_data = value.__dict__.copy()
                # 处理power_ranges中的PowerRange对象
                if 'power_ranges' in comp_data:
                    power_ranges = []
                    for pr in comp_data['power_ranges']:
                        if hasattr(pr, '__dict__'):
                            power_ranges.append(pr.__dict__)
                        else:
                            power_ranges.append(pr)
                    comp_data['power_ranges'] = power_ranges
                # 处理num_components_range中的ComponentNumRange对象
                if 'num_components_range' in comp_data:
                    ncr = comp_data['num_components_range']
                    if hasattr(ncr, '__dict__'):
                        comp_data['num_components_range'] = ncr.__dict__
                    else:
                        comp_data['num_components_range'] = ncr
                data[key] = comp_data
            elif isinstance(value, DomainConfig):
                data[key] = value.__dict__
            elif isinstance(value, CoolingConfig):
                data[key] = value.__dict__
            elif isinstance(value, SolverConfig):
                data[key] = value.__dict__
            elif isinstance(value, DecimalPrecision):
                data[key] = value.__dict__
            elif isinstance(value, list) and value and isinstance(value[0], GenerationStage):
                data[key] = [stage.value for stage in value]
            else:
                data[key] = value
        return data
    
    def to_json(self, filepath: str):
        """保存为JSON文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DataGenerationConfig':
        """从字典创建配置"""
        # 处理嵌套配置
        if 'component' in data:
            comp_data = data['component']
            # 处理功率区间
            if 'power_ranges' in comp_data:
                power_ranges = []
                for pr in comp_data['power_ranges']:
                    if isinstance(pr, PowerRange):
                        power_ranges.append(pr)
                    else:
                        power_ranges.append(PowerRange(**pr))
                comp_data['power_ranges'] = power_ranges
            # 处理元件数量范围
            if 'num_components_range' in comp_data:
                if isinstance(comp_data['num_components_range'], dict):
                    comp_data['num_components_range'] = ComponentNumRange(**comp_data['num_components_range'])
            data['component'] = ComponentConfig(**comp_data)
            
        if 'domain' in data:
            data['domain'] = DomainConfig(**data['domain'])
        if 'cooling' in data:
            data['cooling'] = CoolingConfig(**data['cooling'])
        if 'solver' in data:
            data['solver'] = SolverConfig(**data['solver'])
        
        # 处理精度配置
        if 'decimal_precision' in data:
            if isinstance(data['decimal_precision'], DecimalPrecision):
                # 已经是DecimalPrecision对象，不需要转换
                pass
            else:
                data['decimal_precision'] = DecimalPrecision(**data['decimal_precision'])
        
        # 处理阶段枚举
        if 'enabled_stages' in data:
            data['enabled_stages'] = [GenerationStage(stage) for stage in data['enabled_stages']]
        
        return cls(**data)
    
    @classmethod
    def from_json(cls, filepath: str) -> 'DataGenerationConfig':
        """从JSON文件加载配置"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    @classmethod
    def from_yaml(cls, filepath: str) -> 'DataGenerationConfig':
        """从YAML文件加载配置"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)


@dataclass
class LayoutResult:
    """布局生成结果"""
    sample_id: int
    success: bool
    message: str
    layout_domain: Tuple[float, float]
    components: List[Dict[str, Any]]
    cooling_lines: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "success": self.success,
            "message": self.message,
            "layout_domain": self.layout_domain,
            "components": self.components,
            "cooling_lines": self.cooling_lines
        }
    
    def to_json(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LayoutResult':
        return cls(**data)
    
    @classmethod
    def from_json(cls, filepath: str) -> 'LayoutResult':
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class TemperatureResult:
    """温度场计算结果"""
    sample_id: int
    success: bool
    message: str
    boundary_temperature: float
    thermal_conductivity: float
    temperature_field: List[List[float]]
    heat_source_matrix: List[List[float]]
    max_temperature: float
    min_temperature: float
    avg_temperature: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "success": self.success,
            "message": self.message,
            "boundary_temperature": self.boundary_temperature,
            "thermal_conductivity": self.thermal_conductivity,
            "temperature_field": self.temperature_field,
            "heat_source_matrix": self.heat_source_matrix,
            "max_temperature": self.max_temperature,
            "min_temperature": self.min_temperature,
            "avg_temperature": self.avg_temperature
        }
    
    def to_json(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TemperatureResult':
        return cls(**data)
    
    @classmethod
    def from_json(cls, filepath: str) -> 'TemperatureResult':
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class DataGenerationResult:
    """完整数据生成结果"""
    sample_id: int
    success: bool
    message: str
    layout_result: Optional[LayoutResult] = None
    temperature_result: Optional[TemperatureResult] = None
    output_files: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "success": self.success,
            "message": self.message,
            "layout_result": self.layout_result.to_dict() if self.layout_result else None,
            "temperature_result": self.temperature_result.to_dict() if self.temperature_result else None,
            "output_files": self.output_files
        }
    
    def to_json(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DataGenerationResult':
        layout_result = None
        if data.get('layout_result'):
            layout_result = LayoutResult.from_dict(data['layout_result'])
        
        temperature_result = None
        if data.get('temperature_result'):
            temperature_result = TemperatureResult.from_dict(data['temperature_result'])
        
        return cls(
            sample_id=data['sample_id'],
            success=data['success'],
            message=data['message'],
            layout_result=layout_result,
            temperature_result=temperature_result,
            output_files=data.get('output_files', [])
        )
    
    @classmethod
    def from_json(cls, filepath: str) -> 'DataGenerationResult':
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
