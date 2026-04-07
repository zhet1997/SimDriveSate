"""
量纲变换模块

实现基于缩放系数的数据变换
"""

import numpy as np
from typing import Dict, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def get_thermal_conductivity(config: Dict) -> float:
    """
    从配置中获取导热率，兼容新旧格式
    
    Args:
        config: 样本配置字典
    
    Returns:
        float: 导热率值
    """
    # 新格式1: sample_info.json中的thermal_conductivity
    if "thermal_conductivity" in config:
        return config["thermal_conductivity"]
    # 新格式2: solver_config.thermal_conductivity
    elif "solver_config" in config and "thermal_conductivity" in config["solver_config"]:
        return config["solver_config"]["thermal_conductivity"]
    # 旧格式: material_kappa
    elif "material_kappa" in config:
        return config["material_kappa"]
    else:
        raise KeyError("无法找到导热率字段，请检查数据格式")


def map_to_scaled_config(
    original_config: Dict,
    scales: Dict[str, float]
) -> Dict:
    """
    将原始配置映射为缩放后的配置
    
    Args:
        original_config: 原始样本配置
        scales: 缩放系数字典
    
    Returns:
        Dict: 缩放后的配置
    
    Notes:
        需要缩放的字段：
        - layout_domain: 布局域尺寸
        - boundary_temperature: 边界温度
        - material_kappa: 导热率（保持不变）
        - components: 元件参数（几何、功率）
        - cooling_lines: 散热线参数
    """
    scaled_config = original_config.copy()
    
    L = scales["length"]
    T = scales["temperature"]
    P_total = scales["power"]
    P_density = scales["power_density"]
    A_scale = scales["area"]
    
    # 1. 缩放布局域
    scaled_config["layout_domain"] = [
        x * L for x in original_config["layout_domain"]
    ]
    
    # 2. 缩放边界温度
    scaled_config["boundary_temperature"] = (
        original_config["boundary_temperature"] * T
    )
    
    # 3. 导热率保持不变（约束）
    # 支持多种数据格式
    if "thermal_conductivity" in original_config:
        # 新格式1: sample_info.json中的thermal_conductivity
        scaled_config["thermal_conductivity"] = (
            original_config["thermal_conductivity"] * scales["thermal_conductivity"]
        )
    elif "solver_config" in original_config and "thermal_conductivity" in original_config["solver_config"]:
        # 新格式2: solver_config.thermal_conductivity
        if "solver_config" not in scaled_config:
            scaled_config["solver_config"] = {}
        scaled_config["solver_config"]["thermal_conductivity"] = (
            original_config["solver_config"]["thermal_conductivity"] * scales["thermal_conductivity"]
        )
    else:
        # 旧格式: material_kappa
        scaled_config["material_kappa"] = (
            get_thermal_conductivity(original_config) * scales["thermal_conductivity"]
        )
    
    # 4. 缩放元件参数
    scaled_config["components"] = []
    for comp in original_config["components"]:
        scaled_comp = comp.copy()
        
        # 缩放几何参数
        for key in ["width", "height", "radius", "length"]:
            if key in scaled_comp:
                scaled_comp[key] = comp[key] * L
        
        # 缩放中心坐标
        if "center" in scaled_comp:
            scaled_comp["center"] = [x * L for x in comp["center"]]
        
        # 缩放面积
        if "area" in scaled_comp:
            scaled_comp["area"] = comp["area"] * A_scale
        
        # 缩放功率密度
        if "power" in scaled_comp:
            scaled_comp["power"] = comp["power"] * P_density
        
        # 缩放总功率
        if "total_power" in scaled_comp:
            scaled_comp["total_power"] = comp["total_power"] * P_total
        
        scaled_config["components"].append(scaled_comp)
    
    # 5. 缩放冷却线
    if "cooling_lines" in original_config:
        scaled_config["cooling_lines"] = []
        for line in original_config["cooling_lines"]:
            scaled_line = line.copy()
            
            if "length" in scaled_line:
                scaled_line["length"] = line["length"] * L
            
            if "endpoints" in scaled_line:
                scaled_line["endpoints"] = [
                    [x * L for x in pt] for pt in line["endpoints"]
                ]
            
            scaled_config["cooling_lines"].append(scaled_line)
    
    # 6. 保持单位说明
    if "units" in original_config:
        scaled_config["units"] = original_config["units"]
    
    logger.info("配置映射完成")
    logger.info(f"  原始布局域: {original_config['layout_domain']}")
    logger.info(f"  缩放布局域: {scaled_config['layout_domain']}")
    logger.info(f"  原始边界温度: {original_config['boundary_temperature']:.2f}K")
    logger.info(f"  缩放边界温度: {scaled_config['boundary_temperature']:.2f}K")
    
    return scaled_config


def map_to_scaled_temperature(
    original_temp: np.ndarray,
    temp_scale: float
) -> np.ndarray:
    """
    将原始温度场映射为理论缩放温度场
    
    Args:
        original_temp: 原始温度场
        temp_scale: 温度缩放系数
    
    Returns:
        np.ndarray: 缩放后的温度场
    """
    scaled_temp = original_temp * temp_scale
    
    logger.info("温度场映射完成")
    logger.info(f"  原始范围: [{original_temp.min():.1f}, {original_temp.max():.1f}] K")
    logger.info(f"  缩放范围: [{scaled_temp.min():.1f}, {scaled_temp.max():.1f}] K")
    
    return scaled_temp.astype(np.float32)


def map_to_scaled_heat_source(
    original_heat: np.ndarray,
    power_density_scale: float
) -> np.ndarray:
    """
    将原始热源矩阵映射为理论缩放热源矩阵
    
    Args:
        original_heat: 原始热源矩阵
        power_density_scale: 功率密度缩放系数
    
    Returns:
        np.ndarray: 缩放后的热源矩阵
    """
    scaled_heat = original_heat * power_density_scale
    
    logger.info("热源矩阵映射完成")
    logger.info(f"  原始范围: [{original_heat.min():.1f}, {original_heat.max():.1f}] W/m²")
    logger.info(f"  缩放范围: [{scaled_heat.min():.1f}, {scaled_heat.max():.1f}] W/m²")
    
    return scaled_heat.astype(np.float32)


def transform_sample(
    original_config: Dict,
    original_temp: np.ndarray,
    original_heat: np.ndarray,
    scales: Dict[str, float]
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """
    完整变换单个样本
    
    Args:
        original_config: 原始配置
        original_temp: 原始温度场
        original_heat: 原始热源矩阵
        scales: 缩放系数
    
    Returns:
        Tuple: (缩放配置, 缩放温度场, 缩放热源)
    """
    scaled_config = map_to_scaled_config(original_config, scales)
    scaled_temp = map_to_scaled_temperature(original_temp, scales["temperature"])
    scaled_heat = map_to_scaled_heat_source(original_heat, scales["power_density"])
    
    logger.info("样本完整变换完成")
    
    return scaled_config, scaled_temp, scaled_heat


def inverse_transform_temperature(
    scaled_temp: np.ndarray,
    temp_scale: float
) -> np.ndarray:
    """
    逆变换：从缩放温度场恢复原始温度场
    
    Args:
        scaled_temp: 缩放后的温度场
        temp_scale: 温度缩放系数
    
    Returns:
        np.ndarray: 原始温度场
    """
    original_temp = scaled_temp / temp_scale
    logger.debug(f"温度场逆变换: scale={temp_scale:.4f}")
    return original_temp.astype(np.float32)


def verify_transform_consistency(
    original_config: Dict,
    scaled_config: Dict,
    scales: Dict[str, float],
    tolerance: float = 1e-5
) -> bool:
    """
    验证变换的一致性
    
    Args:
        original_config: 原始配置
        scaled_config: 缩放配置
        scales: 缩放系数
        tolerance: 容忍度
    
    Returns:
        bool: 是否一致
    """
    # 验证布局域
    for i, (orig, scaled) in enumerate(zip(
        original_config["layout_domain"],
        scaled_config["layout_domain"]
    )):
        expected = orig * scales["length"]
        if abs(scaled - expected) > tolerance:
            logger.error(f"布局域[{i}]不一致: {scaled} != {expected}")
            return False
    
    # 验证边界温度
    orig_temp = original_config["boundary_temperature"]
    scaled_temp = scaled_config["boundary_temperature"]
    expected_temp = orig_temp * scales["temperature"]
    if abs(scaled_temp - expected_temp) > tolerance:
        logger.error(f"边界温度不一致: {scaled_temp} != {expected_temp}")
        return False
    
    # 验证导热率（应保持不变）
    orig_kappa = get_thermal_conductivity(original_config)
    scaled_kappa = get_thermal_conductivity(scaled_config)
    if abs(scaled_kappa - orig_kappa) > tolerance:
        logger.error(f"导热率变化: {scaled_kappa} != {orig_kappa}")
        return False
    
    logger.info("变换一致性验证通过")
    return True


