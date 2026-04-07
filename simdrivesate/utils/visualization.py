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
    mesh_size: Optional[Tuple[int, int]] = None,
    cooling_lines: Optional[List[Dict]] = None
) -> None:
    """
    可视化布局结果
    
    Args:
        components: 元件列表（包含center坐标）
        layout_domain: 布局域尺寸 (width, height)
        save_path: 保存路径，None则显示
        show_grid: 是否显示网格线
        mesh_size: 网格尺寸 (N, M)
        cooling_lines: 散热线列表，每个散热线包含 edge, endpoints, length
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
    
    # 绘制散热线
    if cooling_lines:
        for i, cooling_line in enumerate(cooling_lines):
            endpoints = cooling_line.get('endpoints', [])
            edge = cooling_line.get('edge', 'unknown')
            length = cooling_line.get('length', 0)
            
            if len(endpoints) == 2:
                (x1, y1), (x2, y2) = endpoints
                
                # 根据边缘位置选择颜色
                edge_colors = {
                    'top': 'blue',
                    'bottom': 'cyan',
                    'left': 'green',
                    'right': 'lime'
                }
                line_color = edge_colors.get(edge, 'blue')
                
                # 绘制散热线（用粗线表示）
                ax.plot(
                    [x1, x2], [y1, y2],
                    color=line_color,
                    linewidth=5,
                    linestyle='-',
                    label=f'散热线 ({edge})' if i == 0 or edge != cooling_lines[i-1].get('edge') else '',
                    alpha=0.7,
                    zorder=10,  # 确保散热线在元件上层
                    solid_capstyle='round'
                )
                
                # 在散热线端点添加标记
                ax.plot([x1, x2], [y1, y2], 'o', color=line_color, 
                       markersize=6, markeredgecolor='white', markeredgewidth=1.5, zorder=11)
                
                # 在散热线中点添加长度标注
                mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
                ax.text(
                    mid_x, mid_y,
                    f'{length*100:.1f}cm',
                    ha='center',
                    va='bottom' if edge in ['top', 'bottom'] else 'center',
                    fontsize=8,
                    color=line_color,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=line_color, alpha=0.8)
                )
        
        # 添加图例
        if cooling_lines:
            ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    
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
    layout_domain = tuple(layout_data['layout_domain'].values())
    mesh_size = tuple(layout_data['mesh_size']) if 'mesh_size' in layout_data else None
    cooling_lines = layout_data.get('cooling_lines', [])
    
    visualize_layout(
        components=components,
        layout_domain=layout_domain,
        save_path=save_path,
        show_grid=show_grid,
        mesh_size=mesh_size,
        cooling_lines=cooling_lines
    )

