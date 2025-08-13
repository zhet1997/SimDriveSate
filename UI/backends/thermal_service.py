"""
热仿真计算服务
从thermal_backend.py迁移的核心热仿真计算逻辑
"""

import time
import numpy as np
from typing import List, Dict, Tuple, Any
from .base_service import ComputationService


class ThermalService(ComputationService):
    """热仿真计算服务 - 基于有限元方法的温度场计算"""
    
    def __init__(self):
        self.default_layout_domain = (0.2, 0.2)
        self.default_mesh_size = (256, 256)
        self.default_boundary_temp = 298.0  # K
        # 热仿真求解器暂时不可用
        self.solver_available = False
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                boundary_temperature=298.0,
                thermal_conductivity=1.0,
                **kwargs) -> Dict[str, Any]:
        """
        计算热仿真温度场
        
        Args:
            json_components: JSON格式组件数据
            grid_shape: 网格形状 (height, width)
            layout_domain: 布局域尺寸 (width, height) 单位：米
            boundary_temperature: 边界温度 (K)
            thermal_conductivity: 热导率
            
        Returns:
            包含温度场数据和元数据的字典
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
            
            print(f"[ThermalService] 开始热仿真计算: 组件数={len(json_components)}, 网格={grid_shape}")
            
            # 当前热仿真求解器不可用时，生成模拟温度场
            if not self.solver_available:
                print("[ThermalService] 热仿真求解器不可用，生成模拟温度场")
                temperature_field = self._generate_mock_temperature_field(
                    json_components, grid_shape, layout_domain, boundary_temperature
                )
            else:
                # TODO: 实际的热仿真计算
                temperature_field = self._compute_actual_thermal_simulation(
                    json_components, grid_shape, layout_domain, boundary_temperature, thermal_conductivity
                )
            
            computation_time = time.time() - start_time
            
            return {
                "data": temperature_field,
                "metadata": {
                    "computation_type": "THERMAL_SIMULATION",
                    "grid_shape": grid_shape,
                    "layout_domain": layout_domain,
                    "boundary_temperature": boundary_temperature,
                    "thermal_conductivity": thermal_conductivity,
                    "component_count": len(json_components),
                    "units": "K",
                    "solver_type": "mock" if not self.solver_available else "fenics"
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
                "error": f"热仿真计算失败: {str(e)}"
            }
    
    def _generate_mock_temperature_field(self, json_components: List[Dict[str, Any]], 
                                       grid_shape: Tuple[int, int],
                                       layout_domain: Tuple[float, float],
                                       boundary_temp: float) -> np.ndarray:
        """生成模拟的温度场数据"""
        height, width = grid_shape
        temperature_field = np.full((height, width), boundary_temp)
        
        # 根据组件功率分布生成热点
        for comp in json_components:
            if comp.get('power', 0) > 0:
                center = comp.get('center', [0, 0])
                power = comp.get('power', 0)
                
                # 转换坐标到网格位置
                grid_x = int((center[0] / layout_domain[0]) * width)
                grid_y = int((center[1] / layout_domain[1]) * height)
                
                # 确保坐标在有效范围内
                grid_x = max(0, min(width - 1, grid_x))
                grid_y = max(0, min(height - 1, grid_y))
                
                # 计算温度增量（简化模型）
                temp_increase = power / 1000.0  # 简单的功率到温度转换
                
                # 在组件周围创建热点（高斯分布）
                sigma = min(width, height) * 0.05  # 热扩散范围
                for y in range(max(0, grid_y - int(3*sigma)), min(height, grid_y + int(3*sigma))):
                    for x in range(max(0, grid_x - int(3*sigma)), min(width, grid_x + int(3*sigma))):
                        distance_sq = (x - grid_x)**2 + (y - grid_y)**2
                        heat_contribution = temp_increase * np.exp(-distance_sq / (2 * sigma**2))
                        temperature_field[y, x] += heat_contribution
        
        return temperature_field
    
    def _compute_actual_thermal_simulation(self, json_components: List[Dict[str, Any]],
                                         grid_shape: Tuple[int, int],
                                         layout_domain: Tuple[float, float],
                                         boundary_temp: float,
                                         thermal_conductivity: float) -> np.ndarray:
        """实际的热仿真计算（需要FEniCS求解器）"""
        # TODO: 集成实际的热仿真求解器
        # 这里需要调用FEniCS或其他FEM求解器
        print("[ThermalService] 实际热仿真求解器尚未实现")
        return self._generate_mock_temperature_field(
            json_components, grid_shape, layout_domain, boundary_temp
        )
    
    def validate_input(self, json_components: List[Dict[str, Any]], 
                      grid_shape: Tuple[int, int]) -> Tuple[bool, str]:
        """验证热仿真输入数据"""
        # 调用基类验证
        is_valid, error_msg = super().validate_input(json_components, grid_shape)
        if not is_valid:
            return False, error_msg
        
        # 热仿真特定验证
        for i, comp in enumerate(json_components):
            # 检查功率字段
            if "power" not in comp:
                return False, f"组件 {i} 缺少power字段"
            
            try:
                power = float(comp["power"])
                if power < 0:
                    return False, f"组件 {i} 的功率不能为负数"
            except (ValueError, TypeError):
                return False, f"组件 {i} 的功率必须是数值类型"
            
            # 检查形状特定字段
            shape = comp.get("shape", "")
            if shape == "rect":
                if "width" not in comp or "height" not in comp:
                    return False, f"矩形组件 {i} 缺少width或height字段"
            elif shape == "circle":
                if "radius" not in comp:
                    return False, f"圆形组件 {i} 缺少radius字段"
            elif shape == "capsule":
                if "length" not in comp or "width" not in comp:
                    return False, f"胶囊组件 {i} 缺少length或width字段"
        
        return True, "热仿真输入验证通过"
