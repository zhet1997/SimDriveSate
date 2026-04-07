"""
量纲变换验证模块

验证变换的正确性，可选调用求解器进行真实验证
"""

import numpy as np
from typing import Dict, Tuple, Optional
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


def validate_transformation(
    original_config: Dict,
    scaled_config: Dict,
    scales: Dict[str, float]
) -> Tuple[bool, str]:
    """
    验证量纲变换的理论正确性
    
    Args:
        original_config: 原始配置
        scaled_config: 缩放配置
        scales: 缩放系数
    
    Returns:
        Tuple[bool, str]: (是否有效, 消息)
    """
    try:
        # 1. 验证导热率约束
        if not np.isclose(scales["thermal_conductivity"], 1.0, atol=1e-6):
            return False, f"导热率约束失效: {scales['thermal_conductivity']:.6f} != 1.0"
        
        # 2. 验证布局域缩放
        orig_domain = original_config["layout_domain"]
        scaled_domain = scaled_config["layout_domain"]
        L = scales["length"]
        
        for i, (o, s) in enumerate(zip(orig_domain, scaled_domain)):
            if not np.isclose(s, o * L, rtol=1e-5):
                return False, f"布局域[{i}]缩放错误: {s} != {o * L}"
        
        # 3. 验证边界温度缩放
        orig_temp = original_config["boundary_temperature"]
        scaled_temp = scaled_config["boundary_temperature"]
        T = scales["temperature"]
        
        if not np.isclose(scaled_temp, orig_temp * T, rtol=1e-5):
            return False, f"边界温度缩放错误: {scaled_temp} != {orig_temp * T}"
        
        # 4. 验证元件功率缩放
        if "components" in original_config and "components" in scaled_config:
            for i, (orig_comp, scaled_comp) in enumerate(zip(
                original_config["components"],
                scaled_config["components"]
            )):
                if "total_power" in orig_comp and "total_power" in scaled_comp:
                    expected = orig_comp["total_power"] * scales["power"]
                    actual = scaled_comp["total_power"]
                    if not np.isclose(actual, expected, rtol=1e-5):
                        return False, f"元件{i}功率缩放错误: {actual} != {expected}"
        
        logger.info("理论验证通过")
        return True, "理论验证通过"
    
    except Exception as e:
        logger.error(f"验证异常: {str(e)}")
        return False, f"验证异常: {str(e)}"


def compute_residual(
    theory_field: np.ndarray,
    solved_field: np.ndarray,
    metric: str = "rmse"
) -> Dict[str, float]:
    """
    计算理论场与求解场的残差
    
    Args:
        theory_field: 理论缩放场
        solved_field: 求解器计算的场
        metric: 误差度量（rmse/mae/max）
    
    Returns:
        Dict: 残差统计信息
    """
    residual = solved_field - theory_field
    
    stats = {
        'mean': float(np.mean(residual)),
        'std': float(np.std(residual)),
        'min': float(np.min(residual)),
        'max': float(np.max(residual)),
        'rmse': float(np.sqrt(np.mean(residual ** 2))),
        'mae': float(np.mean(np.abs(residual))),
        'max_abs': float(np.max(np.abs(residual))),
        'relative_rmse': float(np.sqrt(np.mean((residual / theory_field) ** 2)))
    }
    
    logger.info(f"残差统计 ({metric}):")
    logger.info(f"  RMSE: {stats['rmse']:.4f}")
    logger.info(f"  MAE: {stats['mae']:.4f}")
    logger.info(f"  Max: {stats['max_abs']:.4f}")
    
    return stats


def solve_and_compare(
    scaled_config: Dict,
    scaled_theory_temp: np.ndarray,
    mesh_size: Tuple[int, int] = (256, 256),
    solver_module: Optional[str] = None
) -> Tuple[Optional[np.ndarray], Optional[Dict]]:
    """
    使用求解器验证变换（可选）
    
    Args:
        scaled_config: 缩放后的配置
        scaled_theory_temp: 理论缩放温度场
        mesh_size: 网格尺寸
        solver_module: 求解器模块路径
    
    Returns:
        Tuple: (求解温度场, 残差统计) 或 (None, None)如果无求解器
    
    Notes:
        如果无法导入求解器，返回None，仅做理论验证
    """
    try:
        # 尝试导入求解器
        if solver_module is None:
            logger.warning("未指定求解器，跳过求解验证")
            return None, None
        
        # 动态导入求解器（避免强依赖）
        import sys
        import importlib.util
        
        spec = importlib.util.spec_from_file_location("solver", solver_module)
        if spec is None or spec.loader is None:
            logger.warning(f"无法加载求解器: {solver_module}")
            return None, None
        
        solver_lib = importlib.util.module_from_spec(spec)
        sys.modules["solver"] = solver_lib
        spec.loader.exec_module(solver_lib)
        
        # 使用求解器
        from scipy.interpolate import griddata
        
        logger.info("初始化求解器...")
        
        layout_domain = tuple(scaled_config["layout_domain"])
        boundary_temp = scaled_config["boundary_temperature"]
        # 兼容新旧格式获取导热率
        if "solver_config" in scaled_config and "thermal_conductivity" in scaled_config["solver_config"]:
            material_kappa = scaled_config["solver_config"]["thermal_conductivity"]
        elif "material_kappa" in scaled_config:
            material_kappa = scaled_config["material_kappa"]
        else:
            raise KeyError("无法找到导热率字段")
        components = scaled_config["components"]
        cooling_lines = scaled_config.get("cooling_lines", [])
        
        solver = solver_lib.TemperatureFieldSolver(
            layout_domain=layout_domain,
            mesh_size=mesh_size,
            u0=boundary_temp,
            tolerance=1e-8,
            kappa=material_kappa
        )
        
        # 设置边界条件
        boundary_endpoints = [line["endpoints"] for line in cooling_lines]
        solver.set_boundary_conditions(boundary_endpoints)
        
        # 生成热源矩阵
        heat_sources = []
        for comp in components:
            src = {
                "shape": comp["shape"],
                "center": comp["center"],
                "power": comp["power"],
                "total_power": comp["total_power"]
            }
            if comp["shape"] == "rect":
                src["width"], src["height"] = comp["width"], comp["height"]
            elif comp["shape"] == "circle":
                src["radius"] = comp["radius"]
            elif comp["shape"] == "capsule":
                src["length"], src["width"] = comp["length"], comp["width"]
                src["rotation"] = comp.get("rotation", 0)
            heat_sources.append(src)
        
        source_matrix = solver.generate_source_matrix(heat_sources)
        
        # 求解温度场
        logger.info("求解温度场...")
        u_solution, function_space = solver.solve()
        
        # 插值到规则网格
        dof_coords = function_space.tabulate_dof_coordinates()
        x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
        solution_values = u_solution.x.array
        
        mesh_N, mesh_M = mesh_size
        domain_width, domain_height = layout_domain
        x_step, y_step = domain_width / mesh_M, domain_height / mesh_N
        x_grid = np.linspace(x_step / 2, domain_width - x_step / 2, mesh_M)
        y_grid = np.linspace(y_step / 2, domain_height - y_step / 2, mesh_N)
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')
        
        temp_grid = griddata(
            points=(x_dof, y_dof),
            values=solution_values,
            xi=(X_grid, Y_grid),
            method='cubic'
        )
        temp_grid[np.isnan(temp_grid)] = boundary_temp
        
        logger.info(f"求解完成: [{temp_grid.min():.1f}, {temp_grid.max():.1f}] K")
        
        # 计算残差
        residual_stats = compute_residual(scaled_theory_temp, temp_grid)
        
        return temp_grid, residual_stats
    
    except ImportError as e:
        logger.warning(f"无法导入求解器: {str(e)}")
        return None, None
    except Exception as e:
        logger.error(f"求解验证失败: {str(e)}")
        return None, None


def check_physical_constraints(
    scaled_config: Dict,
    min_domain: float = 0.1,
    max_domain: float = 10.0,
    min_temp: float = 200.0,
    max_temp: float = 500.0
) -> Tuple[bool, str]:
    """
    检查变换后的物理约束
    
    Args:
        scaled_config: 缩放配置
        min_domain: 最小布局域尺寸(m)
        max_domain: 最大布局域尺寸(m)
        min_temp: 最小温度(K)
        max_temp: 最大温度(K)
    
    Returns:
        Tuple[bool, str]: (是否满足约束, 消息)
    """
    # 检查布局域
    domain = scaled_config["layout_domain"]
    for i, size in enumerate(domain):
        if size < min_domain or size > max_domain:
            return False, f"布局域[{i}]超出范围: {size} not in [{min_domain}, {max_domain}]"
    
    # 检查边界温度
    temp = scaled_config["boundary_temperature"]
    if temp < min_temp or temp > max_temp:
        return False, f"边界温度超出范围: {temp} not in [{min_temp}, {max_temp}]"
    
    # 检查元件功率（非负）
    if "components" in scaled_config:
        for i, comp in enumerate(scaled_config["components"]):
            if "total_power" in comp and comp["total_power"] < 0:
                return False, f"元件{i}功率为负: {comp['total_power']}"
    
    logger.info("物理约束检查通过")
    return True, "物理约束检查通过"


