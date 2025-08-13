"""
UI后端接口适配器
所有后端计算服务的UI适配器类，继承统一基类
"""

import numpy as np
from typing import List, Dict, Tuple, Any
from .base_service import ComputationService
from .sdf_service import SDFService
from .thermal_service import ThermalService
from .prediction_service import PredictionService
from .reconstruction_service import ReconstructionService


class SDFBackend(ComputationService):
    """SDF计算UI适配器"""
    
    def __init__(self):
        self.service = SDFService()
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_size=(0.2, 0.2),
                **kwargs) -> np.ndarray:
        """
        兼容原有UI接口的SDF计算
        
        Returns:
            np.ndarray: SDF数据数组（为了向后兼容）
        """
        result = self.service.compute(json_components, grid_shape, layout_domain=layout_size, **kwargs)
        
        if result["success"]:
            return result["data"]
        else:
            print(f"[SDFBackend] 计算失败: {result['error']}")
            # 返回默认的SDF数据
            return np.full(grid_shape, float('inf'))


class ThermalBackend(ComputationService):
    """热仿真计算UI适配器"""
    
    def __init__(self):
        self.service = ThermalService()
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                boundary_temperature=298.0,
                **kwargs) -> np.ndarray:
        """
        兼容原有UI接口的热仿真计算
        
        Returns:
            np.ndarray: 温度场数据数组
        """
        result = self.service.compute(
            json_components, grid_shape, 
            layout_domain=layout_domain,
            boundary_temperature=boundary_temperature,
            **kwargs
        )
        
        if result["success"]:
            return result["data"]
        else:
            print(f"[ThermalBackend] 计算失败: {result['error']}")
            # 返回默认温度场
            return np.full(grid_shape, boundary_temperature)


class PredictionBackend(ComputationService):
    """ML温度预测UI适配器"""
    
    def __init__(self, model_path=None, scaler_path=None):
        self.service = PredictionService(model_path, scaler_path)
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                **kwargs) -> np.ndarray:
        """
        兼容原有UI接口的ML温度预测
        
        Returns:
            np.ndarray: 预测温度场数据数组
        """
        result = self.service.compute(json_components, grid_shape, layout_domain=layout_domain, **kwargs)
        
        if result["success"]:
            return result["data"]
        else:
            print(f"[PredictionBackend] 预测失败: {result['error']}")
            # 返回默认温度场
            return np.full(grid_shape, 298.0)


class ReconstructionBackend(ComputationService):
    """温度场重构UI适配器"""
    
    def __init__(self, reconstruction_method="voronoi"):
        self.service = ReconstructionService(reconstruction_method)
    
    def compute(self, sensor_data: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                **kwargs) -> np.ndarray:
        """
        兼容原有UI接口的温度场重构
        
        Args:
            sensor_data: 传感器数据列表
            
        Returns:
            np.ndarray: 重构的温度场数据数组
        """
        result = self.service.compute(sensor_data, grid_shape, layout_domain=layout_domain, **kwargs)
        
        if result["success"]:
            return result["data"]
        else:
            print(f"[ReconstructionBackend] 重构失败: {result['error']}")
            # 返回默认温度场
            return np.full(grid_shape, 298.0)
    
    def set_reconstruction_method(self, method: str):
        """设置重构方法"""
        self.service.set_reconstruction_method(method)


class VoronoiBackend(ComputationService):
    """Voronoi图计算UI适配器"""
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                **kwargs) -> np.ndarray:
        """
        Voronoi图计算（简化实现）
        
        Returns:
            np.ndarray: Voronoi区域标识数组
        """
        try:
            from scipy.spatial.distance import cdist
            
            height, width = grid_shape
            
            # 提取组件中心点
            if not json_components:
                return np.zeros(grid_shape)
            
            centers = [comp.get('center', [0, 0]) for comp in json_components]
            centers = np.array(centers)
            
            # 创建网格点
            x_coords = np.linspace(0, layout_domain[0], width)
            y_coords = np.linspace(0, layout_domain[1], height)
            xx, yy = np.meshgrid(x_coords, y_coords)
            grid_points = np.column_stack([xx.ravel(), yy.ravel()])
            
            # 计算最近的组件
            distances = cdist(grid_points, centers)
            nearest_indices = np.argmin(distances, axis=1)
            
            # 重塑为网格形状
            voronoi_field = nearest_indices.reshape(grid_shape)
            
            return voronoi_field.astype(float)
            
        except Exception as e:
            print(f"[VoronoiBackend] 计算失败: {e}")
            return np.zeros(grid_shape)


# 向后兼容：保持原有的类名导出
class ThermalSimulationBackend(ThermalBackend):
    """热仿真后端的别名，保持向后兼容"""
    pass


class PODTemperatureBackend(PredictionBackend):
    """POD温度预测后端的别名，保持向后兼容"""
    pass


# 为了兼容现有的core.interfaces.ComputationBackend接口
class ComputationBackend:
    """兼容旧接口的基类"""
    
    def compute(self, scene_data: List[dict], grid_shape: Tuple[int, int]) -> np.ndarray:
        """旧接口方法，子类需要重写"""
        raise NotImplementedError


# 让SDFBackend同时兼容新旧接口
class SDFBackendCompatible(SDFBackend, ComputationBackend):
    """兼容旧接口的SDF后端"""
    
    def compute(self, scene_data: List[dict], grid_shape: Tuple[int, int], 
                layout_size: Tuple[float, float] = (0.1, 0.1)) -> np.ndarray:
        """兼容旧接口的compute方法"""
        # 转换旧的scene_data格式到新的json_components格式
        json_components = []
        for comp in scene_data:
            # 处理不同的字段名（center vs coords, shape vs type）
            center = comp.get('center', comp.get('coords', [0, 0]))
            shape = comp.get('shape', comp.get('type', 'rect'))
            
            json_comp = {
                'center': center,
                'shape': shape,
                'power': comp.get('power', 0)
            }
            
            # 添加形状特定字段
            if shape == 'rect':
                json_comp['width'] = comp.get('width', 0.01)
                json_comp['height'] = comp.get('height', 0.01)
            elif shape == 'circle':
                json_comp['radius'] = comp.get('radius', 0.005)
            elif shape == 'capsule':
                json_comp['length'] = comp.get('length', 0.02)
                json_comp['width'] = comp.get('width', 0.01)
            
            json_components.append(json_comp)
        
        # 调用新接口
        return super().compute(json_components, grid_shape, layout_size=layout_size)
