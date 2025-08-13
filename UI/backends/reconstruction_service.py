"""
温度场重构服务
从computation/temperature_model_interface.py迁移的温度重构功能
"""

import time
import numpy as np
from typing import List, Dict, Tuple, Any
from .base_service import ComputationService


class ReconstructionService(ComputationService):
    """温度场重构服务 - 从稀疏传感器数据重构完整温度场"""
    
    def __init__(self, reconstruction_method="voronoi"):
        """
        初始化重构服务
        
        Args:
            reconstruction_method: 重构方法 ("voronoi" 或 "idw")
        """
        self.reconstruction_method = reconstruction_method
        self.supported_methods = ["voronoi", "idw"]
    
    def compute(self, sensor_data: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                **kwargs) -> Dict[str, Any]:
        """
        从传感器数据重构温度场
        
        Args:
            sensor_data: 传感器数据列表，格式: [{"position": [x, y], "temperature": float}]
            grid_shape: 网格形状 (height, width)
            layout_domain: 布局域尺寸 (width, height) 单位：米
            
        Returns:
            包含重构温度场数据和元数据的字典
        """
        start_time = time.time()
        
        try:
            # 验证输入
            is_valid, error_msg = self.validate_sensor_data(sensor_data, grid_shape)
            if not is_valid:
                return {
                    "data": None,
                    "metadata": {},
                    "computation_time": time.time() - start_time,
                    "success": False,
                    "error": error_msg
                }
            
            print(f"[ReconstructionService] 开始温度场重构: 传感器数={len(sensor_data)}, 方法={self.reconstruction_method}")
            
            # 根据选择的方法进行重构
            if self.reconstruction_method == "voronoi":
                temperature_field = self._voronoi_reconstruction(sensor_data, grid_shape, layout_domain)
            elif self.reconstruction_method == "idw":
                temperature_field = self._idw_reconstruction(sensor_data, grid_shape, layout_domain)
            else:
                return {
                    "data": None,
                    "metadata": {},
                    "computation_time": time.time() - start_time,
                    "success": False,
                    "error": f"不支持的重构方法: {self.reconstruction_method}"
                }
            
            computation_time = time.time() - start_time
            
            return {
                "data": temperature_field,
                "metadata": {
                    "computation_type": "TEMPERATURE_RECONSTRUCTION",
                    "grid_shape": grid_shape,
                    "layout_domain": layout_domain,
                    "sensor_count": len(sensor_data),
                    "reconstruction_method": self.reconstruction_method,
                    "units": "K"
                },
                "computation_time": computation_time,
                "success": True,
                "error": None
            }
            
        except Exception as e:
            return {
                "data": None,
                "metadata": {},
                "computation_time": time.time() - start_time,
                "success": False,
                "error": f"温度场重构失败: {str(e)}"
            }
    
    def _voronoi_reconstruction(self, sensor_data: List[Dict[str, Any]], 
                              grid_shape: Tuple[int, int],
                              layout_domain: Tuple[float, float]) -> np.ndarray:
        """使用泰森多边形算法重构温度场"""
        from scipy.spatial.distance import cdist
        
        height, width = grid_shape
        
        # 提取传感器位置和温度
        sensor_positions = np.array([sensor['position'] for sensor in sensor_data])
        sensor_temperatures = np.array([sensor['temperature'] for sensor in sensor_data])
        
        # 如果只有一个传感器，整个区域使用该温度
        if len(sensor_positions) == 1:
            return np.full(grid_shape, sensor_temperatures[0])
        
        # 创建网格点（转换为实际坐标）
        x_coords = np.linspace(0, layout_domain[0], width)
        y_coords = np.linspace(0, layout_domain[1], height)
        xx, yy = np.meshgrid(x_coords, y_coords)
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        
        # 计算每个网格点到各传感器的距离
        distances = cdist(grid_points, sensor_positions)
        
        # 找到每个网格点最近的传感器
        nearest_sensor_indices = np.argmin(distances, axis=1)
        
        # 分配温度值
        temperature_field = sensor_temperatures[nearest_sensor_indices]
        
        # 重塑为网格形状
        temperature_field = temperature_field.reshape(grid_shape)
        
        return temperature_field
    
    def _idw_reconstruction(self, sensor_data: List[Dict[str, Any]], 
                          grid_shape: Tuple[int, int],
                          layout_domain: Tuple[float, float],
                          power: float = 2.0) -> np.ndarray:
        """使用反距离加权插值算法重构温度场"""
        height, width = grid_shape
        
        # 提取传感器位置和温度
        sensor_positions = np.array([sensor['position'] for sensor in sensor_data])
        sensor_temperatures = np.array([sensor['temperature'] for sensor in sensor_data])
        
        # 如果只有一个传感器，整个区域使用该温度
        if len(sensor_positions) == 1:
            return np.full(grid_shape, sensor_temperatures[0])
        
        # 创建网格
        x_coords = np.linspace(0, layout_domain[0], width)
        y_coords = np.linspace(0, layout_domain[1], height)
        xx, yy = np.meshgrid(x_coords, y_coords)
        
        temperature_field = np.zeros((height, width))
        
        for i in range(height):
            for j in range(width):
                point = np.array([xx[i, j], yy[i, j]])
                
                # 计算到各传感器的距离
                distances = np.linalg.norm(sensor_positions - point, axis=1)
                
                # 避免除零错误：如果某个点恰好与传感器重合
                if np.any(distances == 0):
                    idx = np.where(distances == 0)[0][0]
                    temperature_field[i, j] = sensor_temperatures[idx]
                else:
                    # IDW插值
                    weights = 1.0 / (distances ** power)
                    temperature_field[i, j] = np.sum(weights * sensor_temperatures) / np.sum(weights)
        
        return temperature_field
    
    def validate_sensor_data(self, sensor_data: List[Dict[str, Any]], 
                           grid_shape: Tuple[int, int]) -> Tuple[bool, str]:
        """验证传感器数据的有效性"""
        if not isinstance(sensor_data, list):
            return False, "sensor_data必须是列表类型"
        
        if len(sensor_data) == 0:
            return False, "传感器数据不能为空"
        
        if not isinstance(grid_shape, (list, tuple)) or len(grid_shape) != 2:
            return False, "grid_shape必须是包含2个元素的元组或列表"
        
        if not all(isinstance(x, int) and x > 0 for x in grid_shape):
            return False, "grid_shape元素必须是正整数"
        
        # 验证每个传感器数据
        for i, sensor in enumerate(sensor_data):
            if not isinstance(sensor, dict):
                return False, f"传感器 {i} 必须是字典类型"
            
            # 检查必要字段
            if 'position' not in sensor or 'temperature' not in sensor:
                return False, f"传感器 {i} 缺少position或temperature字段"
            
            # 检查位置数据
            position = sensor['position']
            if not isinstance(position, (list, tuple)) or len(position) != 2:
                return False, f"传感器 {i} 的position必须是长度为2的列表或元组"
            
            try:
                float(position[0])
                float(position[1])
            except (ValueError, TypeError):
                return False, f"传感器 {i} 的position坐标必须是数值类型"
            
            # 检查温度数据
            temperature = sensor['temperature']
            if not isinstance(temperature, (int, float)):
                return False, f"传感器 {i} 的temperature必须是数值类型"
            
            if temperature < 0:  # 温度不能低于0K
                return False, f"传感器 {i} 的温度不能低于0K"
        
        return True, "传感器数据验证通过"
    
    def set_reconstruction_method(self, method: str):
        """设置重构方法"""
        if method in self.supported_methods:
            self.reconstruction_method = method
        else:
            raise ValueError(f"不支持的重构方法: {method}，支持的方法: {self.supported_methods}")
