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
        
        # 设置FEniCS路径
        self._setup_fenics_path()
        self.solver_available = True  # 在同一项目中，直接可用
    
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
            
            # 直接使用FEniCS求解器
            temperature_field = self._call_fenics_solver(
                json_components, grid_shape, layout_domain, boundary_temperature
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
    
    def _setup_fenics_path(self):
        """设置FEniCS模块路径"""
        import sys
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        fenics_dir = os.path.join(project_root, "pythonForFenics")
        if os.path.exists(fenics_dir) and fenics_dir not in sys.path:
            sys.path.insert(0, fenics_dir)
    
    def _call_fenics_solver(self, json_components: List[Dict], grid_shape: Tuple,
                           layout_domain: Tuple, boundary_temp: float) -> np.ndarray:
        """直接调用FEniCS求解器 - 简化版本"""
        
        # 导入FEniCS求解器
        import sys
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'pythonForFenics'))
        
        from test_fenicsx_solver import TemperatureFieldSolver
        from scipy.interpolate import griddata
        
        print(f"[ThermalService] FEniCS求解：{len(json_components)}个组件, 网格{grid_shape}")
        
        # 1. 分离热源和散热器
        heat_sources = []
        boundary_conditions = []
        
        for comp in json_components:
            if comp.get('shape') == 'radiator':
                # 散热器转为边界条件，包含温度值
                start = comp.get('start_point', [0, 0])
                end = comp.get('end_point', [0, 0])
                cooling_temp = comp.get('cooling_temperature', 273.0)
                boundary_conditions.append((tuple(start), tuple(end), cooling_temp))
            elif comp.get('power', 0) > 0:
                # 热源组件
                heat_sources.append(comp)
        
        # 2. 创建求解器并求解（参考data_generator.py的成功模式）
        print(f"[ThermalService] 创建求解器: layout_domain={layout_domain}, grid_shape={grid_shape}")
        temp_solver = TemperatureFieldSolver(layout_domain, grid_shape)
        if boundary_conditions:
            temp_solver.set_boundary_conditions(boundary_conditions)
            print(f"[ThermalService] 设置边界条件: {len(boundary_conditions)}个")
        else:
            print("[ThermalService] 使用默认边界条件")
        
        print(f"[ThermalService] 生成热源矩阵: {len(heat_sources)}个热源")
        source_matrix = temp_solver.generate_source_matrix(heat_sources)
        print(f"[ThermalService] 热源矩阵形状: {source_matrix.shape}")
        
        print(f"[ThermalService] 开始求解，边界温度: {boundary_temp}K")
        try:
            u_sol, V = temp_solver.solve(u0=boundary_temp)
            print(f"[ThermalService] 求解成功")
        except Exception as solve_error:
            print(f"[ThermalService] 求解失败: {solve_error}")
            raise
        
        # 3. 获取结果并插值
        dof_coords = V.tabulate_dof_coordinates()
        x, y = dof_coords[:, 0], dof_coords[:, 1]
        values = u_sol.x.array
        
        # 4. 插值到规则网格
        height, width = grid_shape
        x_grid = np.linspace(0, layout_domain[0], width)
        y_grid = np.linspace(0, layout_domain[1], height)
        X, Y = np.meshgrid(x_grid, y_grid, indexing='xy')
        
        temp_field = griddata((x, y), values, (X, Y), method='cubic')
        temp_field[np.isnan(temp_field)] = boundary_temp
        
        print(f"[ThermalService] 求解完成: {temp_field.min():.1f}-{temp_field.max():.1f}K")
        return temp_field
