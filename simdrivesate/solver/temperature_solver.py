"""
温度场求解器高级接口

提供更高级的温度场求解接口，支持完整的求解流程和结果处理。
"""

import numpy as np
from scipy.interpolate import griddata
from typing import List, Tuple, Dict, Optional, Any
from .interfaces import SolverConfig, SolverResult, HeatSource, BoundaryCondition
from .fenicsx_solver import FenicsxSolver


class TemperatureFieldSolver:
    """温度场求解器高级接口"""
    
    def __init__(self, config: SolverConfig):
        """
        初始化温度场求解器
        
        Args:
            config: 求解器配置
        """
        self.config = config
        self.solver = FenicsxSolver(config)
        self.result = None
        
        # 计算网格参数
        self.layout_width, self.layout_height = config.layout_domain
        self.mesh_nx, self.mesh_ny = config.mesh_size
        self.grid_width = self.layout_width / self.mesh_nx
        self.grid_height = self.layout_height / self.mesh_ny
    
    def set_boundary_conditions(self, boundary_conditions) -> 'TemperatureFieldSolver':
        """
        设置边界条件
        
        Args:
            boundary_conditions: 边界条件列表，可以是BoundaryCondition对象列表或端点坐标列表
            
        Returns:
            self (支持链式调用)
        """
        # 兼容性处理：如果传入的是端点坐标列表，转换为BoundaryCondition对象
        if boundary_conditions and isinstance(boundary_conditions[0], (list, tuple)):
            # 传入的是端点坐标列表，转换为BoundaryCondition对象
            self.boundary_conditions = [
                BoundaryCondition(
                    endpoints=endpoints,
                    temperature=self.config.boundary_temperature
                ) for endpoints in boundary_conditions
            ]
        else:
            # 传入的是BoundaryCondition对象列表
            self.boundary_conditions = boundary_conditions
        return self
    
    def solve(self, heat_sources: List[HeatSource]) -> SolverResult:
        """
        求解温度场
        
        Args:
            heat_sources: 热源列表
            
        Returns:
            求解结果
        """
        # try:
        # 调用核心求解器
        u_sol, V = self.solver.solve(heat_sources, getattr(self, 'boundary_conditions', []))
        
        # 提取温度场数据
        dof_coords = V.tabulate_dof_coordinates()
        x = dof_coords[:, 0]
        y = dof_coords[:, 1]
        solution_values = u_sol.x.array
        
        # 插值到规则网格
        temperature_matrix = self._interpolate_to_grid(x, y, solution_values)
        
        # 创建结果对象
        self.result = SolverResult(
            success=True,
            temperature_field=temperature_matrix,
            source_matrix=self.solver.source_matrix,
            function_space=V,
            message="求解成功"
        )
        
        # 计算统计信息
        self.result.calculate_statistics()
        
        return self.result

    
    def _interpolate_to_grid(self, x: np.ndarray, y: np.ndarray, values: np.ndarray) -> np.ndarray:
        """
        将温度场插值到规则网格
        
        Args:
            x: x坐标
            y: y坐标
            values: 温度值
            
        Returns:
            插值后的温度矩阵
        """
        # 生成规则网格
        x_step = self.layout_width / self.mesh_nx
        y_step = self.layout_height / self.mesh_ny
        x_grid = np.linspace(x_step/2, self.layout_width - x_step/2, self.mesh_nx)
        y_grid = np.linspace(y_step/2, self.layout_height - y_step/2, self.mesh_ny)
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')
        
        # 插值
        temp_matrix = griddata(
            (x, y), values, (X_grid, Y_grid), method='cubic'
        )
        
        # 填充异常值
        temp_matrix[np.isnan(temp_matrix)] = self.config.boundary_temperature
        
        return temp_matrix
    
    def get_temperature_at_point(self, x: float, y: float) -> float:
        """
        获取指定点的温度
        
        Args:
            x: x坐标
            y: y坐标
            
        Returns:
            温度值
        """
        if self.result is None or not self.result.success:
            raise RuntimeError("请先成功求解温度场")
        
        # 计算网格索引
        i = int(np.clip(y / self.layout_height * self.mesh_ny, 0, self.mesh_ny - 1))
        j = int(np.clip(x / self.layout_width * self.mesh_nx, 0, self.mesh_nx - 1))
        
        return float(self.result.temperature_field[i, j])
    
    def get_max_temperature_location(self) -> Tuple[float, float]:
        """
        获取最高温度位置
        
        Returns:
            (x, y) 坐标
        """
        if self.result is None or not self.result.success:
            raise RuntimeError("请先成功求解温度场")
        
        # 找到最高温度位置
        max_idx = np.unravel_index(np.argmax(self.result.temperature_field), 
                                 self.result.temperature_field.shape)
        
        # 转换为物理坐标
        x_step = self.layout_width / self.mesh_nx
        y_step = self.layout_height / self.mesh_ny
        x = (max_idx[1] + 0.5) * x_step
        y = (max_idx[0] + 0.5) * y_step
        
        return (float(x), float(y))
    
    def get_temperature_statistics(self) -> Dict[str, float]:
        """
        获取温度场统计信息
        
        Returns:
            统计信息字典
        """
        if self.result is None or not self.result.success:
            raise RuntimeError("请先成功求解温度场")
        
        return {
            "max_temperature": self.result.max_temperature,
            "min_temperature": self.result.min_temperature,
            "average_temperature": self.result.average_temperature,
            "temperature_range": self.result.max_temperature - self.result.min_temperature
        }
    
    def save_result(self, file_path: str) -> None:
        """
        保存求解结果到JSON文件
        
        Args:
            file_path: 保存路径
        """
        if self.result is None:
            raise RuntimeError("没有可保存的结果")
        
        self.result.to_json(file_path)
    
    @classmethod
    def load_result(cls, file_path: str) -> SolverResult:
        """
        从JSON文件加载求解结果
        
        Args:
            file_path: 文件路径
            
        Returns:
            求解结果
        """
        return SolverResult.from_json(file_path)


def solve_from_definition_file(json_path: str, output_dir: Optional[str] = None) -> SolverResult:
    """
    从样本定义JSON文件独立运行求解器
    
    这是一个独立的函数，仅凭 sample_definition.json 即可完成温度场计算。
    不依赖数据生成器或其他模块。
    
    Args:
        json_path: sample_definition.json 文件路径
        output_dir: 输出目录（如果为None，则输出到JSON文件所在目录）
    
    Returns:
        SolverResult: 求解结果
    
    Example:
        >>> from simdrivesate.solver import solve_from_definition_file
        >>> result = solve_from_definition_file("sample_0001/sample_definition.json")
        >>> print(f"Max temperature: {result.max_temperature:.2f} K")
    """
    import json
    from pathlib import Path
    import logging
    
    logger = logging.getLogger(__name__)
    
    # 读取样本定义
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Sample definition file not found: {json_path}")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        sample_data = json.load(f)
    
    logger.info(f"Loading sample definition from {json_path}")
    
    # 提取布局域尺寸
    if isinstance(sample_data['layout_domain'], dict):
        layout_domain = (
            sample_data['layout_domain']['width'],
            sample_data['layout_domain']['height']
        )
    else:
        layout_domain = tuple(sample_data['layout_domain'])
    
    # 提取求解器配置
    solver_cfg = sample_data['solver_config']
    mesh_size = tuple(solver_cfg['mesh_size'])
    boundary_temp = solver_cfg['boundary_temperature']
    thermal_cond = solver_cfg['thermal_conductivity']
    tolerance = solver_cfg.get('numerical_tolerance', 1e-8)
    
    # 创建求解器配置
    config = SolverConfig(
        layout_domain=layout_domain,
        mesh_size=mesh_size,
        boundary_temperature=boundary_temp,
        thermal_conductivity=thermal_cond,
        tolerance=tolerance
    )
    
    logger.info(f"Solver config: domain={layout_domain}, mesh={mesh_size}, "
                f"T_boundary={boundary_temp:.2f}K, kappa={thermal_cond:.3f}W/(m·K)")
    
    # 创建求解器
    solver = TemperatureFieldSolver(config)
    
    # 构建边界条件（从冷却线）
    boundary_conditions = []
    for cooling_line in sample_data['cooling_lines']:
        bc = BoundaryCondition(
            endpoints=(
                tuple(cooling_line['endpoints'][0]),
                tuple(cooling_line['endpoints'][1])
            ),
            temperature=cooling_line['temperature']
        )
        boundary_conditions.append(bc)
    
    solver.set_boundary_conditions(boundary_conditions)
    
    # 构建热源（从元件）
    heat_sources = []
    for comp in sample_data['components']:
        # 创建HeatSource对象
        hs = HeatSource(
            id=comp['id'],
            shape=comp['shape'],
            center=tuple(comp['center']),
            power=comp['power'],
            width=comp.get('width'),
            height=comp.get('height'),
            radius=comp.get('radius'),
            length=comp.get('length'),
            rotation=comp.get('rotation')
        )
        heat_sources.append(hs)
    
    # 运行求解
    logger.info(f"Running solver with {len(heat_sources)} heat sources and {len(boundary_conditions)} boundary conditions")
    result = solver.solve(heat_sources)
    
    if not result.success:
        logger.error(f"Solver failed: {result.message}")
        return result
    
    logger.info(f"Solver completed successfully. T_max={result.max_temperature:.2f}K, "
                f"T_min={result.min_temperature:.2f}K, T_avg={result.average_temperature:.2f}K")
    
    # 保存结果
    if output_dir is None:
        output_dir = json_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存为.npy文件
    if result.temperature_field is not None:
        temp_file = output_dir / "temperature.npy"
        np.save(temp_file, result.temperature_field)
        logger.info(f"Saved temperature field to {temp_file}")
    
    # 可选：是否在求解路径保存热源矩阵（默认不保存）
    if  result.source_matrix is not None:
        source_file = output_dir / "heat_source.npy"
        np.save(source_file, result.source_matrix)
        logger.info(f"Saved heat source matrix to {source_file}")
    
    return result
