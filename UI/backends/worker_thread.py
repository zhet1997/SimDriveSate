"""
简化的后台计算线程 - 兼容原有接口
集成新的backends模块
"""

from typing import List, Dict, Tuple
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal


class Worker(QObject):
    """后台计算工作线程 - 使用新的backends模块"""
    
    # 定义信号
    computation_complete = pyqtSignal(np.ndarray)  # 发送SDF计算结果
    temperature_reconstruction_complete = pyqtSignal(np.ndarray)  # 发送温度重构结果
    
    def __init__(self):
        super().__init__()
        
    def compute(self, scene_data: List[Dict], grid_shape: Tuple[int, int]):
        """执行SDF计算并发送结果"""
        try:
            from backends import SDFBackend
            
            # 创建SDF后端
            sdf_backend = SDFBackend()
            
            # 执行计算
            result = sdf_backend.compute(scene_data, grid_shape, layout_size=(0.2, 0.2))
            
            # 发送结果
            self.computation_complete.emit(result)
            
        except Exception as e:
            print(f"[Worker] SDF计算失败: {e}")
            # 发送空结果避免UI卡住
            self.computation_complete.emit(np.zeros(grid_shape))
    
    def compute_temperature_reconstruction(self, sensor_data: List[Dict], grid_shape: Tuple[int, int]):
        """执行温度场重构计算"""
        try:
            from backends import ReconstructionBackend
            
            print(f"[Worker] 开始温度重构: {len(sensor_data)} 个传感器")
            
            # 创建重构后端
            reconstruction_backend = ReconstructionBackend(reconstruction_method="voronoi")
            
            # 执行重构
            result = reconstruction_backend.compute(sensor_data, grid_shape, layout_domain=(0.2, 0.2))
            
            # 发送结果
            self.temperature_reconstruction_complete.emit(result)
            
        except Exception as e:
            print(f"[Worker] 温度重构失败: {e}")
            # 发送默认温度场避免UI卡住
            self.temperature_reconstruction_complete.emit(np.full(grid_shape, 298.0))
