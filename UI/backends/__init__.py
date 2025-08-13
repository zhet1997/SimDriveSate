"""
计算后端模块 - 重构后的统一接口
"""

# 导入统一基类
from .base_service import ComputationService, FieldType

# 导入核心计算服务
from .sdf_service import SDFService
from .thermal_service import ThermalService
from .prediction_service import PredictionService
from .reconstruction_service import ReconstructionService

# 导入UI适配器接口
from .interfaces import (
    SDFBackend, ThermalBackend, PredictionBackend, ReconstructionBackend, VoronoiBackend,
    ThermalSimulationBackend, PODTemperatureBackend, SDFBackendCompatible, ComputationBackend
)

__all__ = [
    # 基础服务类
    'ComputationService', 'FieldType',
    'SDFService', 'ThermalService', 'PredictionService', 'ReconstructionService',
    
    # UI适配器（主要接口）
    'SDFBackend', 'ThermalBackend', 'PredictionBackend', 'ReconstructionBackend', 'VoronoiBackend',
    
    # 向后兼容的接口
    'ThermalSimulationBackend', 'PODTemperatureBackend', 'SDFBackendCompatible', 'ComputationBackend'
]
