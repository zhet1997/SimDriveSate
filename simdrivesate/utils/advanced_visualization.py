"""
高级可视化模块

提供复杂的多子图对比可视化功能
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# 禁止matplotlib的DEBUG日志，避免大量字体查找信息
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
logging.getLogger('PIL').setLevel(logging.WARNING)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_dimensional_comparison(
    original_data: Dict,
    scaled_data: Dict,
    scales: Dict[str, float],
    save_dir: Path
) -> None:
    """
    绘制完整的量纲变换对比（布局+温度+热源）
    
    Args:
        original_data: 原始数据字典
            - config: 配置
            - temperature: 温度场
            - heat_source: 热源矩阵
        scaled_data: 缩放数据字典（同上）
        scales: 缩放系数
        save_dir: 保存目录
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 绘制布局对比
    plot_layout_comparison(
        original_data['config']['components'],
        scaled_data['config']['components'],
        tuple(original_data['config']['layout_domain']),
        tuple(scaled_data['config']['layout_domain']),
        save_path=save_dir / "layout_comparison.png"
    )
    
    # 绘制温度场对比
    plot_temperature_comparison(
        original_data['temperature'],
        scaled_data['temperature'],
        tuple(original_data['config']['layout_domain']),
        tuple(scaled_data['config']['layout_domain']),
        scales,
        save_path=save_dir / "temperature_comparison.png"
    )
    
    # 绘制热源对比
    plot_heat_source_comparison(
        original_data['heat_source'],
        scaled_data['heat_source'],
        tuple(original_data['config']['layout_domain']),
        tuple(scaled_data['config']['layout_domain']),
        original_data['config'].get('cooling_lines', []),
        scaled_data['config'].get('cooling_lines', []),
        save_path=save_dir / "heat_source_comparison.png"
    )
    
    logger.info(f"完整对比图已保存到: {save_dir}")


def plot_layout_comparison(
    original_components: List[Dict],
    scaled_components: List[Dict],
    original_domain: Tuple[float, float],
    scaled_domain: Tuple[float, float],
    save_path: Optional[Path] = None
) -> None:
    """
    绘制原始与缩放后的布局对比
    
    Args:
        original_components: 原始元件列表
        scaled_components: 缩放元件列表
        original_domain: 原始布局域 (width, height)
        scaled_domain: 缩放布局域 (width, height)
        save_path: 保存路径
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Component Layout Comparison", fontsize=14, fontweight="bold")
    
    # 原始布局
    _plot_layout_single(original_components, original_domain, "Original Layout", ax1)
    ax1.set_title(f"Original (Domain: {original_domain[0]:.2f}×{original_domain[1]:.2f}m)")
    
    # 缩放布局
    _plot_layout_single(scaled_components, scaled_domain, "Scaled Layout", ax2)
    ax2.set_title(f"Scaled (Domain: {scaled_domain[0]:.2f}×{scaled_domain[1]:.2f}m)")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"布局对比图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def _plot_layout_single(
    components: List[Dict],
    domain: Tuple[float, float],
    title: str,
    ax: plt.Axes
) -> None:
    """绘制单个布局（辅助函数）"""
    layout_width, layout_height = domain
    
    shape_colors = {
        'rect': '#FF6B6B',
        'circle': '#4ECDC4',
        'capsule': '#45B7D1'
    }
    
    ax.set_xlim(0, layout_width)
    ax.set_ylim(0, layout_height)
    ax.set_aspect('equal')
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    
    for comp in components:
        cx, cy = comp["center"]
        shape = comp["shape"]
        color = shape_colors.get(shape, '#888888')
        
        if shape == "rect":
            w, h = comp["width"], comp["height"]
            rect = Rectangle(
                (cx - w / 2, cy - h / 2), w, h,
                fill=True, facecolor=color, edgecolor='black',
                linewidth=2, alpha=0.7
            )
            ax.add_patch(rect)
            label_text = f"ID:{comp['id']}\nP:{comp['total_power']:.1f}W\n{w:.2f}×{h:.2f}m"
        
        elif shape == "circle":
            r = comp["radius"]
            circle = Circle(
                (cx, cy), r,
                fill=True, facecolor=color, edgecolor='black',
                linewidth=2, alpha=0.7
            )
            ax.add_patch(circle)
            label_text = f"ID:{comp['id']}\nP:{comp['total_power']:.1f}W\nR:{r:.2f}m"
        
        elif shape == "capsule":
            length, width = comp["length"], comp["width"]
            rotation = comp.get("rotation", 0)
            radius = width / 2
            rect_len = length - width
            
            if rotation == 0:
                rect = Rectangle(
                    (cx - rect_len / 2, cy - radius), rect_len, width,
                    fill=True, facecolor=color, edgecolor='black',
                    linewidth=2, alpha=0.7
                )
                ax.add_patch(rect)
                ax.add_patch(Circle((cx - rect_len / 2, cy), radius,
                                   fill=True, facecolor=color, edgecolor='black',
                                   linewidth=2, alpha=0.7))
                ax.add_patch(Circle((cx + rect_len / 2, cy), radius,
                                   fill=True, facecolor=color, edgecolor='black',
                                   linewidth=2, alpha=0.7))
            else:
                rect = Rectangle(
                    (cx - radius, cy - rect_len / 2), width, rect_len,
                    fill=True, facecolor=color, edgecolor='black',
                    linewidth=2, alpha=0.7
                )
                ax.add_patch(rect)
                ax.add_patch(Circle((cx, cy - rect_len / 2), radius,
                                   fill=True, facecolor=color, edgecolor='black',
                                   linewidth=2, alpha=0.7))
                ax.add_patch(Circle((cx, cy + rect_len / 2), radius,
                                   fill=True, facecolor=color, edgecolor='black',
                                   linewidth=2, alpha=0.7))
            
            label_text = f"ID:{comp['id']}\nP:{comp['total_power']:.1f}W\n{length:.2f}×{width:.2f}m"
        
        ax.text(
            cx, cy, label_text,
            ha='center', va='center', fontsize=8,
            color='white', fontweight='bold'
        )


def plot_temperature_comparison(
    original_temp: np.ndarray,
    scaled_temp: np.ndarray,
    original_domain: Tuple[float, float],
    scaled_domain: Tuple[float, float],
    scales: Dict[str, float],
    save_path: Optional[Path] = None
) -> None:
    """
    绘制温度场对比
    
    Args:
        original_temp: 原始温度场
        scaled_temp: 缩放温度场
        original_domain: 原始域尺寸
        scaled_domain: 缩放域尺寸
        scales: 缩放系数
        save_path: 保存路径
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Temperature Field Comparison (T-scale: {scales['temperature']:.4f})",
        fontsize=14, fontweight="bold"
    )
    
    # 原始温度场
    im1 = ax1.imshow(
        original_temp, cmap='jet', aspect='equal', origin='lower',
        extent=[0, original_domain[0], 0, original_domain[1]]
    )
    ax1.set_title("Original Temperature")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    plt.colorbar(im1, ax=ax1, label='Temperature (K)')
    
    # 缩放温度场
    im2 = ax2.imshow(
        scaled_temp, cmap='jet', aspect='equal', origin='lower',
        extent=[0, scaled_domain[0], 0, scaled_domain[1]]
    )
    ax2.set_title("Scaled Temperature")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    plt.colorbar(im2, ax=ax2, label='Temperature (K)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"温度场对比图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_heat_source_comparison(
    original_heat: np.ndarray,
    scaled_heat: np.ndarray,
    original_domain: Tuple[float, float],
    scaled_domain: Tuple[float, float],
    original_cooling: List[Dict],
    scaled_cooling: List[Dict],
    save_path: Optional[Path] = None
) -> None:
    """
    绘制热源矩阵对比
    
    Args:
        original_heat: 原始热源矩阵
        scaled_heat: 缩放热源矩阵
        original_domain: 原始域尺寸
        scaled_domain: 缩放域尺寸
        original_cooling: 原始散热线
        scaled_cooling: 缩放散热线
        save_path: 保存路径
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Heat Source Matrix Comparison", fontsize=14, fontweight="bold")
    
    # 原始热源
    _plot_heat_source_single(
        original_heat, (0, original_domain[0]), (0, original_domain[1]),
        original_cooling, "Original Heat Source", ax1
    )
    
    # 缩放热源
    _plot_heat_source_single(
        scaled_heat, (0, scaled_domain[0]), (0, scaled_domain[1]),
        scaled_cooling, "Scaled Heat Source", ax2
    )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"热源对比图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def _plot_heat_source_single(
    source_matrix: np.ndarray,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    cooling_lines: List[Dict],
    title: str,
    ax: plt.Axes
) -> None:
    """绘制单个热源矩阵（辅助函数）"""
    im = ax.imshow(
        source_matrix, cmap='hot', aspect='equal', origin='lower',
        extent=[x_range[0], x_range[1], y_range[0], y_range[1]]
    )
    
    # 绘制散热线
    for line in cooling_lines:
        if 'endpoints' in line:
            (x1, y1), (x2, y2) = line['endpoints']
            ax.plot([x1, x2], [y1, y2], 'k-', linewidth=4, alpha=0.8)
            ax.plot([x1, x2], [y1, y2], 'w-', linewidth=3, alpha=0.9)
            ax.plot([x1, x2], [y1, y2], 'ko', markersize=6)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Heat Flux (W/m²)')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(title)


