"""
量纲分析模块

基于物理量纲分析的正交基变换，确保导热率κ不变
"""

import numpy as np
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def define_dimensional_constraints() -> np.ndarray:
    """
    定义量纲约束：导热率κ必须不变
    
    Returns:
        np.ndarray: 量纲向量 [M指数, L指数, t指数, T指数]
    
    Notes:
        导热率κ的量纲: [M^1 L^2 t^-3 T^-1]
        - M: 质量
        - L: 长度
        - t: 时间
        - T: 温度
    """
    kappa_dim = np.array([1, 2, -3, -1])
    logger.debug(f"导热率量纲约束: {kappa_dim}")
    return kappa_dim


def find_orthogonal_basis(kappa_dim: np.ndarray) -> List[np.ndarray]:
    """
    计算量纲零空间的正交基（3个自由度）
    
    Args:
        kappa_dim: 导热率量纲向量
    
    Returns:
        List[np.ndarray]: 三个标准正交基向量
    
    Notes:
        - 基向量满足：basis · kappa_dim = 0
        - 基向量之间正交且归一化
    """
    # 计算零空间
    A = kappa_dim.reshape(1, -1)
    _, _, Vh = np.linalg.svd(A)
    null_space = Vh[1:].T
    
    alpha1, alpha2, alpha3 = null_space[:, 0], null_space[:, 1], null_space[:, 2]
    
    # 验证正交性
    dot1 = np.dot(alpha1, kappa_dim)
    dot2 = np.dot(alpha2, kappa_dim)
    dot3 = np.dot(alpha3, kappa_dim)
    
    if not (np.isclose(dot1, 0) and np.isclose(dot2, 0) and np.isclose(dot3, 0)):
        logger.warning(f"基向量不满足κ约束: {dot1:.6f}, {dot2:.6f}, {dot3:.6f}")
    
    # Gram-Schmidt正交化
    alpha2 = alpha2 - (np.dot(alpha2, alpha1) / np.dot(alpha1, alpha1)) * alpha1
    alpha3 = alpha3 - (np.dot(alpha3, alpha1) / np.dot(alpha1, alpha1)) * alpha1 - \
             (np.dot(alpha3, alpha2) / np.dot(alpha2, alpha2)) * alpha2
    
    # 归一化
    alpha1 = alpha1 / np.linalg.norm(alpha1)
    alpha2 = alpha2 / np.linalg.norm(alpha2)
    alpha3 = alpha3 / np.linalg.norm(alpha3)
    
    # 打印基向量
    dim_labels = ["α_M（质量）", "α_L（长度）", "α_t（时间）", "α_T（温度）"]
    logger.info("标准正交基生成完成:")
    for i, (vec, name) in enumerate(zip([alpha1, alpha2, alpha3], ["基1", "基2", "基3"]), 1):
        rounded = [float(x) for x in vec.round(4)]
        logger.info(f"  {name}: {rounded}")
    
    return [alpha1, alpha2, alpha3]


def calculate_alpha_vector(
    basis: List[np.ndarray],
    coefficients: List[float]
) -> np.ndarray:
    """
    根据系数组合正交基，生成完整α向量
    
    Args:
        basis: 三个标准正交基向量
        coefficients: 三个系数 [c1, c2, c3]
    
    Returns:
        np.ndarray: α向量 [α_M, α_L, α_t, α_T]
    
    Notes:
        α = c1 * basis[0] + c2 * basis[1] + c3 * basis[2]
    """
    if len(coefficients) != 3:
        raise ValueError(f"需要3个系数，得到{len(coefficients)}个")
    
    alpha = coefficients[0] * basis[0] + coefficients[1] * basis[1] + coefficients[2] * basis[2]
    
    # 打印α向量
    dim_labels = ["α_M（质量）", "α_L（长度）", "α_t（时间）", "α_T（温度）"]
    alpha_rounded = [float(x) for x in alpha.round(4)]
    logger.info(f"α向量 (系数={coefficients}):")
    for key, val in zip(dim_labels, alpha_rounded):
        logger.info(f"  {key}: {val}")
    
    return alpha


def calculate_scaling_factors(alpha: np.ndarray) -> Dict[str, float]:
    """
    从α向量计算完整缩放系数
    
    Args:
        alpha: α向量 [α_M, α_L, α_t, α_T]
    
    Returns:
        Dict[str, float]: 各物理量的缩放系数
            - mass: exp(α_M)
            - length: exp(α_L)
            - time: exp(α_t)
            - temperature: exp(α_T)
            - area: exp(2α_L)
            - power: exp(α_M + 2α_L - 3α_t)
            - power_density: exp(α_M - 3α_t)
            - thermal_conductivity: exp(α_M + 2α_L - 3α_t - α_T) ≈ 1
    
    Notes:
        - 基础物理量缩放: scale = exp(α_对应维度)
        - 派生物理量根据量纲组合计算
        - 导热率应恒为1（约束验证）
    """
    # 基础物理量缩放
    mass_scale = np.exp(alpha[0])
    length_scale = np.exp(alpha[1])
    time_scale = np.exp(alpha[2])
    temp_scale = np.exp(alpha[3])
    
    # 派生物理量缩放
    area_scale = length_scale ** 2
    power_scale = (mass_scale * length_scale ** 2) / (time_scale ** 3)
    power_density_scale = power_scale / area_scale
    kappa_scale = (mass_scale * length_scale ** 2) / (time_scale ** 3 * temp_scale)
    
    scales = {
        "mass": mass_scale,
        "length": length_scale,
        "time": time_scale,
        "temperature": temp_scale,
        "area": area_scale,
        "power": power_scale,
        "power_density": power_density_scale,
        "thermal_conductivity": kappa_scale
    }
    
    # 验证约束
    if not np.isclose(scales["thermal_conductivity"], 1.0, atol=1e-6):
        logger.error(f"导热率约束失效: κ_scale={kappa_scale:.6f}")
        raise ValueError("导热率约束失效")
    
    # 打印缩放系数
    logger.info("缩放系数:")
    logger.info(f"  质量: {mass_scale:.4f}")
    logger.info(f"  长度: {length_scale:.4f}")
    logger.info(f"  时间: {time_scale:.4f}")
    logger.info(f"  温度: {temp_scale:.4f}")
    logger.info(f"  面积: {area_scale:.4f}")
    logger.info(f"  总功率: {power_scale:.4f}")
    logger.info(f"  功率密度: {power_density_scale:.4f}")
    logger.info(f"  导热率: {kappa_scale:.6f} (应为1)")
    
    return scales


def get_dimensional_basis_info(basis: List[np.ndarray]) -> Dict:
    """
    获取标准正交基的详细信息
    
    Args:
        basis: 三个标准正交基向量
    
    Returns:
        Dict: 基向量信息
    """
    info = {
        'basis_vectors': [vec.tolist() for vec in basis],
        'dimension_labels': ["M（质量）", "L（长度）", "t（时间）", "T（温度）"],
        'orthogonal': True,
        'normalized': True
    }
    
    # 验证正交性
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            dot_product = np.dot(basis[i], basis[j])
            if not np.isclose(dot_product, 0, atol=1e-6):
                info['orthogonal'] = False
                logger.warning(f"基{i+1}和基{j+1}不正交: 点积={dot_product:.6f}")
    
    # 验证归一化
    for i, vec in enumerate(basis):
        norm = np.linalg.norm(vec)
        if not np.isclose(norm, 1.0, atol=1e-6):
            info['normalized'] = False
            logger.warning(f"基{i+1}未归一化: 模={norm:.6f}")
    
    return info


