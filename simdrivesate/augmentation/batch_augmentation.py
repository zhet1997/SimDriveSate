"""
批量数据增强模块

对数据集应用量纲变换进行数据增强
"""

import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import logging
from datetime import datetime

from .dimensional_analysis import (
    find_orthogonal_basis,
    calculate_alpha_vector,
    calculate_scaling_factors
)
from .dimensional_transform import transform_sample, get_thermal_conductivity
from .validation import validate_transformation, check_physical_constraints
from simdrivesate.layout.sample_def import SampleDefinition
from simdrivesate.utils.sample_io import save_sample_definition

logger = logging.getLogger(__name__)


def convert_to_sample_definition_format(
    scaled_config: Dict,
    original_sample_id: int,
    coefficients: List[float],
    scales: Dict[str, float]
) -> Dict:
    """
    将增强后的配置转换为新的sample_definition.json格式
    
    Args:
        scaled_config: 缩放后的配置（旧格式）
        original_sample_id: 原始样本ID
        coefficients: 变换系数
        scales: 缩放系数
    
    Returns:
        Dict: 新格式的配置
    """
    # 创建新格式的配置
    new_config = {
        "version": "1.0",
        "sample_id": original_sample_id,
        "created_at": datetime.now().isoformat(),
        "augmentation_info": {
            "coefficients": coefficients,
            "scaling_factors": scales,
            "is_augmented": True
        }
    }
    
    # 转换布局域
    if 'layout_domain' in scaled_config:
        if isinstance(scaled_config['layout_domain'], list):
            # 旧格式：[width, height]
            new_config["layout_domain"] = {
                "width": scaled_config['layout_domain'][0],
                "height": scaled_config['layout_domain'][1]
            }
        else:
            # 已经是新格式
            new_config["layout_domain"] = scaled_config['layout_domain']
    
    # 复制组件信息
    new_config["components"] = scaled_config.get('components', [])
    
    # 复制冷却线信息
    new_config["cooling_lines"] = scaled_config.get('cooling_lines', [])
    
    # 创建求解器配置
    new_config["solver_config"] = {
        "mesh_size": [256, 256],  # 默认网格大小
        "boundary_temperature": scaled_config.get('boundary_temperature', 300.0),
        "thermal_conductivity": scaled_config.get('thermal_conductivity', 1.0),
        "numerical_tolerance": 1e-08
    }
    
    # 添加单位信息
    new_config["units"] = {
        "length": "m",
        "temperature": "K", 
        "power": "W",
        "thermal_conductivity": "W/(m·K)"
    }
    
    return new_config


def apply_coefficient_groups(
    sample_dir: Path,
    coefficient_groups: List[List[float]],
    output_root: Path,
    validate: bool = True,
    constraint_ranges: Optional[Dict] = None
) -> List[Dict]:
    """
    对单个样本应用多组系数进行数据增强
    
    Args:
        sample_dir: 样本目录
        coefficient_groups: 系数组列表 [[c1,c2,c3], ...]
        output_root: 输出根目录
        validate: 是否验证变换
        constraint_ranges: 物理约束范围
    
    Returns:
        List[Dict]: 增强结果列表
    """
    # 加载原始数据
    with open(sample_dir / "sample_info.json", 'r') as f:
        original_config = json.load(f)
    
    original_temp = np.load(sample_dir / "temperature.npy")
    original_heat = np.load(sample_dir / "heat_source.npy")
    
    # 生成正交基
    # 热导率 κ 的量纲: [M L^2 t^-3 T^-1]
    kappa_dim = np.array([1, 2, -3, -1], dtype=np.float64)
    basis = find_orthogonal_basis(kappa_dim)
    
    results = []
    
    for i, coefficients in enumerate(coefficient_groups):
        try:
            # 计算缩放系数
            alpha = calculate_alpha_vector(basis, coefficients)
            scales = calculate_scaling_factors(alpha)
            
            # 执行变换
            scaled_config, scaled_temp, scaled_heat = transform_sample(
                original_config, original_temp, original_heat, scales
            )
            
            # 验证变换
            if validate:
                is_valid, msg = validate_transformation(
                    original_config, scaled_config, scales
                )
                if not is_valid:
                    logger.warning(f"系数组{i}验证失败: {msg}")
                    continue
                
                if constraint_ranges is not None:
                    is_valid, msg = check_physical_constraints(
                        scaled_config, **constraint_ranges
                    )
                    if not is_valid:
                        logger.warning(f"系数组{i}约束检查失败: {msg}")
                        continue
            
            # 保存结果
            coeff_str = "_".join([f"{c:.3f}" for c in coefficients])
            output_dir = output_root / f"{sample_dir.name}_coeff_{coeff_str}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存配置（旧格式，保留）
            with open(output_dir / "sample_info.json", 'w') as f:
                json.dump(scaled_config, f, indent=2, ensure_ascii=False)
            
            # 保存数据
            np.save(output_dir / "temperature.npy", scaled_temp)
            np.save(output_dir / "heat_source.npy", scaled_heat)

            # 解析 sample_id
            try:
                name = sample_dir.name
                # 支持 sample_0001 形式
                sample_id = int(''.join([c for c in name if c.isdigit()]))
            except Exception:
                sample_id = 0

            # 解析 mesh_size（从原始温度场尺寸）
            try:
                mesh_h, mesh_w = original_temp.shape[:2]
                mesh_size = [int(mesh_h), int(mesh_w)]
            except Exception:
                mesh_size = [256, 256]

            # 解析导热率
            thermal_kappa = get_thermal_conductivity(scaled_config)

            # 组装 solver_config
            solver_config = {
                "mesh_size": mesh_size,
                "boundary_temperature": scaled_config["boundary_temperature"],
                "thermal_conductivity": float(thermal_kappa),
                "numerical_tolerance": 1e-8
            }

            # 组装 layout_domain（tuple）
            layout_domain = scaled_config["layout_domain"]
            if isinstance(layout_domain, dict):
                layout_tuple = (layout_domain["width"], layout_domain["height"])
            else:
                layout_tuple = tuple(layout_domain)

            # 构造 SampleDefinition 并写出新格式
            sample_def = SampleDefinition(
                sample_id=sample_id,
                layout_domain=layout_tuple,
                components=scaled_config.get("components", []),
                cooling_lines=scaled_config.get("cooling_lines", []),
                solver_config=solver_config,
                units=scaled_config.get("units", None) or {
                    "length": "m",
                    "temperature": "K",
                    "power": "W",
                    "thermal_conductivity": "W/(m·K)"
                }
            )
            save_sample_definition(sample_def, str(output_dir))
            
            results.append({
                'coefficients': coefficients,
                'output_dir': str(output_dir),
                'success': True,
                'scales': scales
            })
            
            logger.info(f"系数组{i}增强成功: {output_dir}")
        
        except Exception as e:
            logger.error(f"系数组{i}处理失败: {str(e)}")
            results.append({
                'coefficients': coefficients,
                'success': False,
                'error': str(e)
            })
    
    return results


def augment_dataset(
    input_root: Path,
    output_root: Path,
    coefficient_groups: List[List[float]],
    sample_pattern: str = "sample_*",
    max_samples: Optional[int] = None,
    validate: bool = True
) -> Dict:
    """
    批量增强整个数据集
    
    Args:
        input_root: 输入数据集根目录
        output_root: 输出根目录
        coefficient_groups: 系数组列表
        sample_pattern: 样本匹配模式
        max_samples: 最大处理样本数
        validate: 是否验证
    
    Returns:
        Dict: 增强统计信息
    """
    input_root = Path(input_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    
    # 获取所有样本
    sample_dirs = sorted(input_root.glob(sample_pattern))
    if max_samples is not None:
        sample_dirs = sample_dirs[:max_samples]
    
    logger.info(f"开始批量增强: {len(sample_dirs)} 个样本 x {len(coefficient_groups)} 组系数")
    
    stats = {
        'total_samples': len(sample_dirs),
        'total_coefficients': len(coefficient_groups),
        'successful_augmentations': 0,
        'failed_augmentations': 0,
        'results': []
    }
    
    for sample_dir in tqdm(sample_dirs, desc="增强样本"):
        if not sample_dir.is_dir():
            continue
        
        results = apply_coefficient_groups(
            sample_dir,
            coefficient_groups,
            output_root,
            validate=validate
        )
        
        stats['results'].extend(results)
        stats['successful_augmentations'] += sum(1 for r in results if r['success'])
        stats['failed_augmentations'] += sum(1 for r in results if not r['success'])
    
    logger.info(f"批量增强完成:")
    logger.info(f"  成功: {stats['successful_augmentations']}")
    logger.info(f"  失败: {stats['failed_augmentations']}")
    
    return stats


def filter_valid_transforms(
    results: List[Dict],
    min_length_scale: float = 0.5,
    max_length_scale: float = 2.0,
    min_temp_scale: float = 0.9,
    max_temp_scale: float = 1.1
) -> List[Dict]:
    """
    过滤有效的变换结果
    
    Args:
        results: 增强结果列表
        min_length_scale: 最小长度缩放
        max_length_scale: 最大长度缩放
        min_temp_scale: 最小温度缩放
        max_temp_scale: 最大温度缩放
    
    Returns:
        List[Dict]: 过滤后的结果
    """
    filtered = []
    
    for result in results:
        if not result.get('success', False):
            continue
        
        scales = result.get('scales', {})
        L = scales.get('length', 1.0)
        T = scales.get('temperature', 1.0)
        
        if (min_length_scale <= L <= max_length_scale and
            min_temp_scale <= T <= max_temp_scale):
            filtered.append(result)
    
    logger.info(f"过滤结果: {len(filtered)}/{len(results)} 个有效变换")
    
    return filtered


def generate_coefficient_grid(
    n_samples: int,
    coeff_range: Tuple[float, float] = (-0.2, 0.2),
    method: str = "random"
) -> List[List[float]]:
    """
    生成系数网格
    
    Args:
        n_samples: 样本数量
        coeff_range: 系数范围
        method: 生成方法（random/grid/latin）
    
    Returns:
        List[List[float]]: 系数组列表
    """
    if method == "random":
        coefficients = np.random.uniform(
            coeff_range[0], coeff_range[1],
            (n_samples, 3)
        )
    elif method == "grid":
        # 网格采样
        n_per_dim = int(np.ceil(n_samples ** (1/3)))
        grid_1d = np.linspace(coeff_range[0], coeff_range[1], n_per_dim)
        grid_3d = np.meshgrid(grid_1d, grid_1d, grid_1d)
        coefficients = np.stack([g.flatten() for g in grid_3d], axis=1)
        coefficients = coefficients[:n_samples]
    else:
        raise ValueError(f"未知方法: {method}")
    
    return coefficients.tolist()


