"""
样本后处理工具

提供单个样本的后处理功能：
- 符号距离场(SDF)生成（元件、散热线）
- 坐标网格生成
"""

import os
import json
import numpy as np
from typing import Tuple, Dict, Any, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def compute_rect_sdf(x: np.ndarray, y: np.ndarray, center: Tuple[float, float], 
                     width: float, height: float) -> np.ndarray:
    """
    计算矩形的符号距离场
    
    Args:
        x, y: 坐标网格
        center: 矩形中心 (cx, cy)
        width: 矩形宽度
        height: 矩形高度
    
    Returns:
        SDF数组，内部为负值，外部为正值
    """
    cx, cy = center
    hw, hh = width / 2, height / 2
    
    # 到矩形中心的距离
    dx = np.abs(x - cx) - hw
    dy = np.abs(y - cy) - hh
    
    # 外部距离
    outside = np.sqrt(np.maximum(dx, 0)**2 + np.maximum(dy, 0)**2)
    
    # 内部距离
    inside = np.minimum(np.maximum(dx, dy), 0)
    
    return outside + inside


def compute_circle_sdf(x: np.ndarray, y: np.ndarray, center: Tuple[float, float], 
                       radius: float) -> np.ndarray:
    """
    计算圆形的符号距离场
    
    Args:
        x, y: 坐标网格
        center: 圆心 (cx, cy)
        radius: 半径
    
    Returns:
        SDF数组，内部为负值，外部为正值
    """
    cx, cy = center
    return np.sqrt((x - cx)**2 + (y - cy)**2) - radius


def compute_capsule_sdf(x: np.ndarray, y: np.ndarray, center: Tuple[float, float],
                        length: float, width: float, rotation: int = 0) -> np.ndarray:
    """
    计算胶囊形的符号距离场
    
    Args:
        x, y: 坐标网格
        center: 胶囊中心 (cx, cy)
        length: 胶囊长度
        width: 胶囊宽度
        rotation: 旋转角度 (0=横向, 90=纵向)
    
    Returns:
        SDF数组，内部为负值，外部为正值
    """
    cx, cy = center
    radius = width / 2
    half_len = (length - width) / 2
    
    # 相对坐标
    dx = x - cx
    dy = y - cy
    
    if rotation == 90:  # 纵向
        dx, dy = dy, dx
    
    # 到线段的距离
    dx = np.abs(dx)
    dx = np.maximum(dx - half_len, 0)
    
    return np.sqrt(dx**2 + dy**2) - radius


def generate_component_sdf(components: List[Dict[str, Any]], 
                           layout_domain: Tuple[float, float],
                           grid_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    从元件列表生成组合的符号距离场
    
    Args:
        components: 元件列表
        layout_domain: 布局域尺寸 (width, height)
        grid_size: 网格尺寸 (nx, ny)
    
    Returns:
        组合SDF，取所有元件SDF的最小值（并集）
    """
    width, height = layout_domain
    nx, ny = grid_size
    
    # 生成坐标网格（左下角为原点，与JSON坐标系统一致）
    x = np.linspace(0, width, nx)
    y = np.linspace(0, height, ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    
    # 初始化为很大的值（远离所有元件）
    combined_sdf = np.full((nx, ny), 1e10, dtype=np.float32)
    
    for comp in components:
        shape = comp['shape']
        center = tuple(comp['center'])  # JSON中的坐标已经是左下角原点
        
        if shape == 'rect':
            sdf = compute_rect_sdf(xx, yy, center, comp['width'], comp['height'])
        elif shape == 'circle':
            sdf = compute_circle_sdf(xx, yy, center, comp['radius'])
        elif shape == 'capsule':
            sdf = compute_capsule_sdf(xx, yy, center, comp['length'], 
                                     comp['width'], comp.get('rotation', 0))
        else:
            logger.warning(f"Unknown shape: {shape}, skipping")
            continue
        
        # 取最小值（并集）
        combined_sdf = np.minimum(combined_sdf, sdf)
    
    return combined_sdf


def generate_cooling_sdf(cooling_lines: List[Dict[str, Any]],
                         layout_domain: Tuple[float, float],
                         grid_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    从散热线列表生成符号距离场
    
    Args:
        cooling_lines: 散热线列表
        layout_domain: 布局域尺寸 (width, height)
        grid_size: 网格尺寸 (nx, ny)
    
    Returns:
        散热线SDF，散热线上为负值，远离为正值
    """
    width, height = layout_domain
    nx, ny = grid_size
    
    # 生成坐标网格（左下角为原点，与JSON坐标系统一致）
    x = np.linspace(0, width, nx)
    y = np.linspace(0, height, ny)
    xx, yy = np.meshgrid(x, y, indexing='ij')
    
    # 初始化为很大的值（远离所有散热线）
    combined_sdf = np.full((nx, ny), 1e10, dtype=np.float32)
    
    line_thickness = 0.01  # 散热线厚度
    
    for line in cooling_lines:
        p1, p2 = line['endpoints']
        x1, y1 = p1
        x2, y2 = p2
        
        # 到线段的距离
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        
        if length < 1e-10:
            continue
        
        # 归一化方向向量
        dx /= length
        dy /= length
        
        # 点到直线的投影
        px = xx - x1
        py = yy - y1
        
        # 沿线段方向的投影长度
        proj = px * dx + py * dy
        proj = np.clip(proj, 0, length)
        
        # 最近点
        closest_x = x1 + proj * dx
        closest_y = y1 + proj * dy
        
        # 距离
        dist = np.sqrt((xx - closest_x)**2 + (yy - closest_y)**2)
        
        # 转为SDF（散热线内部为负）
        sdf = dist - line_thickness
        
        # 取最小值（并集）
        combined_sdf = np.minimum(combined_sdf, sdf)
    
    return combined_sdf


def generate_coordinate_grids(
    layout_domain: Tuple[float, float], 
    grid_size: Tuple[int, int] = (256, 256),
    origin: str = "center"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成物理坐标网格
    
    Args:
        layout_domain: 布局域尺寸 (width, height)
        grid_size: 网格尺寸 (nx, ny)
        origin: 原点位置，"center"表示中心为原点，"corner"表示左下角为原点
    
    Returns:
        (coord_x, coord_y) 坐标网格
    """
    width, height = layout_domain
    nx, ny = grid_size
    
    if origin == "center":
        x = np.linspace(-width/2, width/2, nx)
        y = np.linspace(-height/2, height/2, ny)
    else:  # corner
        x = np.linspace(0, width, nx)
        y = np.linspace(0, height, ny)
    
    xx, yy = np.meshgrid(x, y, indexing='ij')
    
    return xx.astype(np.float32), yy.astype(np.float32)


def preprocess_sample_from_json(
    json_path: str,
    output_dir: str = None,
    gen_component_sdf: bool = True,
    gen_cooling_sdf: bool = True,
    gen_coords: bool = True,
    coord_origin: str = "center"
) -> Dict[str, Any]:
    """
    从 sample_definition.json 生成所有预处理数据
    
    Args:
        json_path: sample_definition.json 文件路径
        output_dir: 输出目录，默认为 JSON 文件所在目录
        gen_component_sdf: 是否生成元件 SDF
        gen_cooling_sdf: 是否生成散热线 SDF
        gen_coords: 是否生成坐标网格
        coord_origin: 坐标原点位置
    
    Returns:
        生成的数据字典 {文件名: 数组}
    """
    json_path = Path(json_path)
    
    if output_dir is None:
        output_dir = json_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取 JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 提取配置
    layout_domain_data = data['layout_domain']
    if isinstance(layout_domain_data, dict):
        layout_domain = (layout_domain_data['width'], layout_domain_data['height'])
    else:
        layout_domain = tuple(layout_domain_data)
    
    grid_size = tuple(data['solver_config']['mesh_size'])
    components = data['components']
    cooling_lines = data['cooling_lines']
    
    generated = {}
    
    # 生成元件 SDF
    if gen_component_sdf:
        logger.info("Generating component SDF...")
        comp_sdf = generate_component_sdf(components, layout_domain, grid_size)
        output_file = output_dir / "sdf.npy"
        np.save(output_file, comp_sdf)
        generated['sdf'] = comp_sdf
        logger.info(f"Saved component SDF to {output_file}")
    
    # 生成散热线 SDF
    if gen_cooling_sdf:
        logger.info("Generating cooling SDF...")
        cool_sdf = generate_cooling_sdf(cooling_lines, layout_domain, grid_size)
        output_file = output_dir / "cooling_sdf.npy"
        np.save(output_file, cool_sdf)
        generated['cooling_sdf'] = cool_sdf
        logger.info(f"Saved cooling SDF to {output_file}")
    
    # 生成坐标网格
    if gen_coords:
        logger.info("Generating coordinate grids...")
        coord_x, coord_y = generate_coordinate_grids(layout_domain, grid_size, coord_origin)
        
        output_file_x = output_dir / "coord_x.npy"
        output_file_y = output_dir / "coord_y.npy"
        
        np.save(output_file_x, coord_x)
        np.save(output_file_y, coord_y)
        
        generated['coord_x'] = coord_x
        generated['coord_y'] = coord_y
        
        logger.info(f"Saved coordinate grids to {output_file_x} and {output_file_y}")
    
    return generated


def batch_preprocess_samples(
    root_dir: str,
    gen_component_sdf: bool = True,
    gen_cooling_sdf: bool = True,
    gen_coords: bool = True,
    coord_origin: str = "center"
) -> Dict[str, Any]:
    """
    批量预处理所有样本
    
    Args:
        root_dir: 包含多个样本目录的根目录
        gen_component_sdf: 是否生成元件 SDF
        gen_cooling_sdf: 是否生成散热线 SDF
        gen_coords: 是否生成坐标网格
        coord_origin: 坐标原点位置
    
    Returns:
        统计信息字典
    """
    root_path = Path(root_dir)
    stats = {'total': 0, 'success': 0, 'failed': 0, 'failed_samples': []}
    
    # 扫描所有包含 sample_definition.json 的目录
    for sample_dir in sorted(root_path.glob("sample_*")):
        if not sample_dir.is_dir():
            continue
        
        json_file = sample_dir / "sample_definition.json"
        if not json_file.exists():
            logger.warning(f"No sample_definition.json in {sample_dir}, skipping")
            continue
        
        stats['total'] += 1
        
        try:
            logger.info(f"Processing {sample_dir.name}...")
            preprocess_sample_from_json(
                json_path=str(json_file),
                output_dir=str(sample_dir),
                gen_component_sdf=gen_component_sdf,
                gen_cooling_sdf=gen_cooling_sdf,
                gen_coords=gen_coords,
                coord_origin=coord_origin
            )
            stats['success'] += 1
            
        except Exception as e:
            logger.error(f"Failed to process {sample_dir.name}: {e}")
            stats['failed'] += 1
            stats['failed_samples'].append(sample_dir.name)
    
    logger.info(f"Batch processing completed: {stats['success']}/{stats['total']} successful")
    
    return stats
