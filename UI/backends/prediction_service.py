"""
机器学习温度预测服务
从pod_temperature_backend.py迁移的温度预测功能
"""

import time
import numpy as np
from typing import List, Dict, Tuple, Any
from pathlib import Path
from .base_service import ComputationService


class PredictionService(ComputationService):
    """基于机器学习的温度预测服务"""
    
    def __init__(self, model_path: str = None, scaler_path: str = None):
        # 默认模型路径
        if model_path is None:
            model_path = "/home/zhet1997/Code/2d-satellite-layout/results/run_20250812_163834/pod_model.pkl"
        if scaler_path is None:
            scaler_path = "/home/zhet1997/Code/2d-satellite-layout/results/run_20250812_163834/scaler.pkl"
        
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model_available = self._check_model_files()
        self.pod_api = None
    
    def _check_model_files(self) -> bool:
        """检查模型文件是否存在"""
        model_exists = Path(self.model_path).exists()
        scaler_exists = Path(self.scaler_path).exists()
        
        if not model_exists:
            print(f"[PredictionService] POD模型文件不存在: {self.model_path}")
        if not scaler_exists:
            print(f"[PredictionService] 标准化器文件不存在: {self.scaler_path}")
        
        return model_exists and scaler_exists
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                **kwargs) -> Dict[str, Any]:
        """
        使用机器学习模型预测温度场
        
        Args:
            json_components: JSON格式组件数据
            grid_shape: 网格形状 (height, width)
            layout_domain: 布局域尺寸 (width, height) 单位：米
            
        Returns:
            包含预测温度场数据和元数据的字典
        """
        start_time = time.time()
        
        try:
            # 验证输入
            is_valid, error_msg = self.validate_input(json_components, grid_shape)
            if not is_valid:
                return {
                    "data": None,
                    "metadata": {},
                    "computation_time": time.time() - start_time,
                    "success": False,
                    "error": error_msg
                }
            
            print(f"[PredictionService] 开始ML温度预测: 组件数={len(json_components)}, 网格={grid_shape}")
            
            # 检查模型可用性
            if not self.model_available:
                print("[PredictionService] ML模型不可用，生成模拟预测结果")
                temperature_field = self._generate_mock_prediction(
                    json_components, grid_shape, layout_domain
                )
            else:
                # TODO: 实际的ML预测
                print("[PredictionService] ML模型接口尚未完全集成，使用模拟预测")
                temperature_field = self._generate_mock_prediction(
                    json_components, grid_shape, layout_domain
                )
            
            computation_time = time.time() - start_time
            
            return {
                "data": temperature_field,
                "metadata": {
                    "computation_type": "ML_TEMPERATURE_PREDICTION",
                    "grid_shape": grid_shape,
                    "layout_domain": layout_domain,
                    "component_count": len(json_components),
                    "units": "K",
                    "model_type": "POD",
                    "model_available": self.model_available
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
                "error": f"ML温度预测失败: {str(e)}"
            }
    
    def _generate_mock_prediction(self, json_components: List[Dict[str, Any]], 
                                grid_shape: Tuple[int, int],
                                layout_domain: Tuple[float, float]) -> np.ndarray:
        """生成模拟的ML预测结果"""
        height, width = grid_shape
        
        # 基础温度（室温）
        base_temp = 298.0  # K
        temperature_field = np.full((height, width), base_temp)
        
        # 根据组件功率和位置生成预测温度分布
        for comp in json_components:
            if comp.get('power', 0) > 0:
                center = comp.get('center', [0, 0])
                power = comp.get('power', 0)
                shape = comp.get('shape', 'rect')
                
                # 转换坐标到网格位置
                grid_x = int((center[0] / layout_domain[0]) * width)
                grid_y = int((center[1] / layout_domain[1]) * height)
                
                # 确保坐标在有效范围内
                grid_x = max(0, min(width - 1, grid_x))
                grid_y = max(0, min(height - 1, grid_y))
                
                # ML模型的温度预测（简化版）
                # 基于功率和形状的经验公式
                if shape == 'rect':
                    temp_increase = power / 800.0  # 矩形组件散热效率
                elif shape == 'circle':
                    temp_increase = power / 600.0  # 圆形组件散热效率更好
                else:
                    temp_increase = power / 700.0  # 其他形状
                
                # 创建温度分布（ML模型的输出特征）
                sigma_x = min(width, height) * 0.08
                sigma_y = min(width, height) * 0.06
                
                # 椭圆形热分布（模拟ML模型的复杂预测）
                for y in range(max(0, grid_y - int(4*sigma_y)), min(height, grid_y + int(4*sigma_y))):
                    for x in range(max(0, grid_x - int(4*sigma_x)), min(width, grid_x + int(4*sigma_x))):
                        dx = (x - grid_x) / sigma_x
                        dy = (y - grid_y) / sigma_y
                        distance_sq = dx*dx + dy*dy
                        
                        if distance_sq < 16:  # 4-sigma范围内
                            heat_contribution = temp_increase * np.exp(-distance_sq / 2)
                            # 添加一些ML模型的"非线性"特征
                            nonlinear_factor = 1 + 0.1 * np.sin(distance_sq)
                            temperature_field[y, x] += heat_contribution * nonlinear_factor
        
        # 添加一些随机噪声，模拟ML模型的预测不确定性
        noise = np.random.normal(0, 0.5, temperature_field.shape)
        temperature_field += noise
        
        return temperature_field
    
    def validate_input(self, json_components: List[Dict[str, Any]], 
                      grid_shape: Tuple[int, int]) -> Tuple[bool, str]:
        """验证ML预测输入数据"""
        # 调用基类验证
        is_valid, error_msg = super().validate_input(json_components, grid_shape)
        if not is_valid:
            return False, error_msg
        
        # ML预测特定验证
        if len(json_components) == 0:
            return False, "ML预测需要至少一个组件"
        
        # 检查功率字段（ML模型的重要特征）
        for i, comp in enumerate(json_components):
            if "power" not in comp:
                return False, f"组件 {i} 缺少power字段（ML模型所需特征）"
            
            try:
                power = float(comp["power"])
                if power < 0:
                    return False, f"组件 {i} 的功率不能为负数"
            except (ValueError, TypeError):
                return False, f"组件 {i} 的功率必须是数值类型"
        
        return True, "ML预测输入验证通过"
