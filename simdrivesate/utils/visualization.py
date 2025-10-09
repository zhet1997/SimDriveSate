"""
可视化工具

提供布局可视化功能
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from typing import List, Dict, Optional, Tuple
import json

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def visualize_layout(
    components: List[Dict],
    layout_domain: Tuple[float, float],
    save_path: Optional[str] = None,
    show_grid: bool = False,
    mesh_size: Optional[Tuple[int, int]] = None
) -> None:
    """
    可视化布局结果
    
    Args:
        components: 元件列表（包含center坐标）
        layout_domain: 布局域尺寸 (width, height)
        save_path: 保存路径，None则显示
        show_grid: 是否显示网格线
        mesh_size: 网格尺寸 (N, M)
    """
    layout_width, layout_height = layout_domain
    
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(0, layout_width)
    ax.set_ylim(0, layout_height)
    ax.set_aspect('equal')
    ax.set_title("布局结果")
    ax.set_xlabel("X 位置 (m)")
    ax.set_ylabel("Y 位置 (m)")
    
    # 绘制网格线
    if show_grid and mesh_size:
        mesh_N, mesh_M = mesh_size
        grid_width = layout_width / mesh_M
        grid_height = layout_height / mesh_N
        
        for i in range(mesh_M + 1):
            x = i * grid_width
            ax.axvline(x, color='gray', linestyle='--', linewidth=0.3, alpha=0.5)
        for i in range(mesh_N + 1):
            y = i * grid_height
            ax.axhline(y, color='gray', linestyle='--', linewidth=0.3, alpha=0.5)
    
    # 绘制元件
    for i, component in enumerate(components):
        if 'center' not in component or component['center'] is None:
            continue
            
        cx, cy = component["center"]
        color = f"C{i % 10}"
        shape = component["shape"]
        
        if shape == "rect":
            w, h = component["width"], component["height"]
            rect = Rectangle(
                (cx - w / 2, cy - h / 2),
                w, h,
                fill=True,
                facecolor=color,
                edgecolor='black',
                linewidth=2,
                alpha=0.7
            )
            ax.add_patch(rect)
        
        elif shape == "circle":
            r = component["radius"]
            circle = Circle(
                (cx, cy),
                r,
                fill=True,
                facecolor=color,
                edgecolor='black',
                linewidth=2,
                alpha=0.7
            )
            ax.add_patch(circle)
        
        elif shape == "capsule":
            length, width = component["length"], component["width"]
            rotation = component.get("rotation", 0)
            radius = width / 2
            rect_length = length - width
            
            if rotation == 0:
                # 横向
                rect = Rectangle(
                    (cx - rect_length / 2, cy - radius),
                    rect_length, width,
                    fill=True,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=2,
                    alpha=0.7
                )
                ax.add_patch(rect)
                ax.add_patch(Circle(
                    (cx - rect_length / 2, cy), radius,
                    fill=True, facecolor=color,
                    edgecolor='black', linewidth=2, alpha=0.7
                ))
                ax.add_patch(Circle(
                    (cx + rect_length / 2, cy), radius,
                    fill=True, facecolor=color,
                    edgecolor='black', linewidth=2, alpha=0.7
                ))
            else:
                # 纵向
                rect = Rectangle(
                    (cx - radius, cy - rect_length / 2),
                    width, rect_length,
                    fill=True,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=2,
                    alpha=0.7
                )
                ax.add_patch(rect)
                ax.add_patch(Circle(
                    (cx, cy - rect_length / 2), radius,
                    fill=True, facecolor=color,
                    edgecolor='black', linewidth=2, alpha=0.7
                ))
                ax.add_patch(Circle(
                    (cx, cy + rect_length / 2), radius,
                    fill=True, facecolor=color,
                    edgecolor='black', linewidth=2, alpha=0.7
                ))
        
        # 添加标签
        power_text = f"P: {component.get('total_power', 0):.1f}W" if 'total_power' in component else ""
        label_text = f"ID: {component['id']}\n{power_text}"
        ax.text(
            cx, cy,
            label_text,
            ha='center',
            va='center',
            fontsize=7,
            color='white',
            fontweight='bold'
        )
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"布局图像已保存至：{save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_layout_from_json(
    layout_json: str,
    save_path: Optional[str] = None,
    show_grid: bool = False
) -> None:
    """
    从JSON文件读取并可视化布局
    
    Args:
        layout_json: 布局结果JSON文件路径
        save_path: 图像保存路径
        show_grid: 是否显示网格
    """
    with open(layout_json, 'r', encoding='utf-8') as f:
        layout_data = json.load(f)
    
    components = layout_data['components']
    layout_domain = tuple(layout_data['layout_domain'])
    mesh_size = tuple(layout_data['mesh_size']) if 'mesh_size' in layout_data else None
    
    visualize_layout(
        components=components,
        layout_domain=layout_domain,
        save_path=save_path,
        show_grid=show_grid,
        mesh_size=mesh_size
    )

