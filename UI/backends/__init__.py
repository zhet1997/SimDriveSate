"""
计算后端模块
"""

from .base_backend import ComputationBackendV2, FieldType, ComputationResult
from .thermal_backend import ThermalSimulationBackend
from .pod_temperature_backend import PODTemperatureBackend
from .voronoi_backend import VoronoiBackend
from .sdf_backend import SDFBackend

__all__ = [
    'ComputationBackendV2', 'FieldType', 'ComputationResult',
    'ThermalSimulationBackend', 'PODTemperatureBackend', 
    'VoronoiBackend', 'SDFBackend'
]
