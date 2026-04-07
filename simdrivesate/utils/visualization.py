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


def visualize_field_from_npy(
    npy_path: str,
    save_path: str,
    layout_domain: Tuple[float, float],
    title: Optional[str] = None,
    cmap: str = 'viridis'
) -> bool:
    """
    可视化单个npy文件。
    - 2D数据: 直接输出图像
    - 3D多通道数据: 通道数<=10时输出subplot，>10跳过不输出
    
    Returns:
        True 表示已成功保存图像；False 表示跳过或失败（不抛异常）
    """
    import numpy as np
    from pathlib import Path
    
    try:
        data = np.load(npy_path)
    except Exception as e:
        print(f"Failed to load {npy_path}: {e}")
        return False
    
    filename = Path(npy_path).stem
    if title is None:
        title_map = {
            'temperature': '温度场 (K)',
            'heat_source': '热源分布 (W/m²)',
            'sdf': '元件SDF',
            'cooling_sdf': '散热线SDF',
            'pmsdf': '功率调制SDF (PMSDF)',
            'coord_x': 'X坐标网格',
            'coord_y': 'Y坐标网格'
        }
        # 处理多通道文件名 (如 sdf_3c, pmsdf_5c)
        base_name = filename.split('_')[0] if '_' in filename else filename
        title = title_map.get(base_name, filename)
    
    # 自动选择colormap
    if cmap == 'viridis' and filename in ['temperature', 'heat_source']:
        cmap = 'hot'
    elif filename.endswith('sdf') or 'sdf_' in filename or filename.startswith('sdf') or filename.startswith('pmsdf'):
        cmap = 'RdBu_r'
    
    # 2D标量场
    if data.ndim == 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(data, extent=[0, layout_domain[0], 0, layout_domain[1]],
                       origin='lower', cmap=cmap, aspect='equal')
        plt.colorbar(im, ax=ax, label=title)
        ax.set_title(title)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return True
    
    # 3D多通道场 (H, W, C)
    if data.ndim == 3:
        channels = data.shape[2]
        if channels > 20:
            print(f"Skip visualize {npy_path}: channels={channels} > 20")
            return False
        
        # 特殊处理单通道情况：直接降维为2D
        if channels == 1:
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(data[:, :, 0], extent=[0, layout_domain[0], 0, layout_domain[1]],
                           origin='lower', cmap=cmap, aspect='equal')
            plt.colorbar(im, ax=ax, label=title)
            ax.set_title(title)
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return True
        
        # 多通道情况：子图网格显示
        cols = min(channels, 5)
        rows = int(np.ceil(channels / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows))
        
        # 统一处理axes为2D数组
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for c in range(rows * cols):
            r, k = divmod(c, cols)
            ax = axes[r, k]
            if c < channels:
                im = ax.imshow(data[:, :, c], extent=[0, layout_domain[0], 0, layout_domain[1]],
                               origin='lower', cmap=cmap, aspect='equal')
                ax.set_title(f"{title} - ch{c}")
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
            else:
                ax.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return True
    
    print(f"Unsupported data shape for {npy_path}: {data.shape}")
    return False


def batch_visualize_samples(samples_dir: str) -> Dict[str, int]:
    """
    批量可视化所有样本目录中的npy文件
    
    Args:
        samples_dir: 样本根目录
        
    Returns:
        统计信息 {'total': int, 'success': int, 'failed': int}
    """
    import numpy as np
    from pathlib import Path
    
    samples_path = Path(samples_dir)
    stats = {'total': 0, 'success': 0, 'failed': 0}
    
    # 要可视化的文件列表
    target_files = ['sdf.npy', 'cooling_sdf.npy', 'heat_source.npy', 'temperature.npy', 'pmsdf.npy']
    
    for sample_dir in sorted(samples_path.glob('sample_*')):
        if not sample_dir.is_dir():
            continue
        
        # 读取layout_domain
        sample_def = sample_dir / 'sample_definition.json'
        if not sample_def.exists():
            continue
        
        with open(sample_def, 'r') as f:
            data = json.load(f)
            layout_domain = tuple(data['layout_domain']) if isinstance(data['layout_domain'], list) else (data['layout_domain']['width'], data['layout_domain']['height'])
        
        # 可视化每个npy文件
        for npy_file in target_files:
            npy_path = sample_dir / npy_file
            if npy_path.exists():
                png_path = npy_path.with_suffix('.png')
                ok = False
                try:
                    ok = visualize_field_from_npy(str(npy_path), str(png_path), layout_domain)
                except Exception as e:
                    print(f"Failed to visualize {npy_path}: {e}")
                    ok = False
                if ok:
                    stats['total'] += 1
                    stats['success'] += 1
        
        # 处理多通道SDF
        for sdf_file in sample_dir.glob('sdf_*c.npy'):
            png_path = sdf_file.with_suffix('.png')
            ok = False
            try:
                ok = visualize_field_from_npy(str(sdf_file), str(png_path), layout_domain)
            except Exception as e:
                print(f"Failed to visualize {sdf_file}: {e}")
                ok = False
            if ok:
                stats['total'] += 1
                stats['success'] += 1
        
        # 处理多通道PMSDF
        for pmsdf_file in sample_dir.glob('pmsdf_*c.npy'):
            png_path = pmsdf_file.with_suffix('.png')
            ok = False
            try:
                ok = visualize_field_from_npy(str(pmsdf_file), str(png_path), layout_domain)
            except Exception as e:
                print(f"Failed to visualize {pmsdf_file}: {e}")
                ok = False
            if ok:
                stats['total'] += 1
                stats['success'] += 1
    
    return stats

