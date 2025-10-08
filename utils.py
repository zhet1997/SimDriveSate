'''
Author: wangqineng zhet3988009@gmail.com
Description: 封装所有可视化相关的工具函数，无需初始化类，直接调用
'''
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from typing import List, Tuple, Dict, Optional, Any
from scipy.spatial.distance import cdist
from shapely.geometry import LineString, Point
from matplotlib.patches import FancyBboxPatch  # 导入依赖
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle, Circle
from mpl_toolkits.axes_grid1 import make_axes_locatable  # 新增导入
def plot_cooling_sdf(sdf_matrix: np.ndarray, x_range: Tuple[float, float],
                     y_range: Tuple[float, float], save_path: str) -> None:
    """可视化散热口的SDF"""
    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        sdf_matrix,
        extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
        cmap='bwr',  # 颜色映射可自定义
        origin="lower"
    )
    plt.colorbar(im, label="Signed Distance (m)")
    plt.title("Cooling Lines SDF")
    plt.xlabel("X Coordinate (m)")
    plt.ylabel("Y Coordinate (m)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
def compute_cooling_sdf(cooling_lines: List[Dict], X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """计算散热线段的符号距离场（SDF）

    Args:
        cooling_lines: 散热线段列表（含端点坐标）
        X, Y: 网格的X、Y坐标矩阵（meshgrid生成）
    Returns:
        sdf: 每个网格点到最近散热线段的距离（浮点矩阵）
    """
    sdf = np.ones_like(X) * float('inf')  # 初始化为无穷大（表示远离所有线段）
    for line in cooling_lines:
        endpoints = line["endpoints"]
        line_geom = LineString(endpoints)  # 转换为Shapely线段对象
        # 遍历每个网格点，计算到线段的距离
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                x, y = X[i, j], Y[i, j]
                point = Point(x, y)
                dist = line_geom.distance(point)
                sdf[i, j] = min(sdf[i, j], dist)  # 保留到最近线段的距离
    # 可根据需求添加“符号”（如线段内部为负、外部为正），此处简化为“到线段的最短距离”
    return sdf
def plot_layout(
        components: List[Dict],
        layout_domain: Tuple[float, float],
        mesh_size: Tuple[int, int],
        save_path: Optional[str] = None
):
    """绘制布局图（支持胶囊横向/纵向旋转）"""
    layout_width, layout_height = layout_domain
    mesh_N, mesh_M = mesh_size
    grid_width = layout_width / mesh_M  # x方向网格单元尺寸
    grid_height = layout_height / mesh_N  # y方向网格单元尺寸

    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    ax.set_xlim(0, layout_width)
    ax.set_ylim(0, layout_height)
    ax.set_aspect('equal')
    ax.set_title("Component Layout")
    ax.set_xlabel("X Coordinate (m)")
    ax.set_ylabel("Y Coordinate (m)")
    ax.set_xticks([])  # 隐藏x轴刻度
    ax.set_yticks([])  # 隐藏y轴刻度

    # 绘制元件
    for comp in components:
        cx, cy = comp["center"]
        color = f"C{comp['id']}"  # 按ID分配颜色

        if comp["shape"] == "rect":
            # 矩形绘制逻辑不变
            w, h = comp["width"], comp["height"]
            rect = Rectangle(
                (cx - w / 2, cy - h / 2), w, h,
                fill=True, facecolor=color, edgecolor='none', alpha=0.7)
            ax.add_patch(rect)

        elif comp["shape"] == "circle":
            # 圆形绘制逻辑不变
            r = comp["radius"]
            circle = Circle(
                (cx, cy), r,
                fill=True, facecolor=color, edgecolor='none', alpha=0.7)
            ax.add_patch(circle)

        elif comp["shape"] == "capsule":
            # 胶囊绘制逻辑（新增旋转支持）
            length = comp["length"]
            width = comp["width"]
            rotation = comp.get("rotation", 0)  # 获取旋转角度（默认0°）
            radius = width / 2
            rect_len = length - width  # 中间矩形的长度

            if rotation == 0:
                # 横向：长轴沿X轴（原有逻辑）
                # 中间矩形（x方向延伸）
                rect = Rectangle(
                    (cx - rect_len / 2, cy - radius),  # 左下角坐标
                    rect_len, width,  # 宽（x方向）、高（y方向）
                    fill=True, facecolor=color, edgecolor='none', alpha=0.7)
                ax.add_patch(rect)
                # 两端半圆（左右分布）
                ax.add_patch(Circle((cx - rect_len / 2, cy), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))
                ax.add_patch(Circle((cx + rect_len / 2, cy), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))

            elif rotation == 90:
                # 纵向：长轴沿Y轴（新增逻辑）
                # 中间矩形（y方向延伸）
                rect = Rectangle(
                    (cx - radius, cy - rect_len / 2),  # 左下角坐标
                    width, rect_len,  # 宽（x方向）、高（y方向）
                    fill=True, facecolor=color, edgecolor='none', alpha=0.7)
                ax.add_patch(rect)
                # 两端半圆（上下分布）
                ax.add_patch(Circle((cx, cy - rect_len / 2), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))
                ax.add_patch(Circle((cx, cy + rect_len / 2), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))

        # 标注元件信息（ID和功率）
        ax.text(
            cx, cy,
            f"ID: {comp['id']}\n{comp['total_power']}W",
            ha='center', va='center', fontsize=11, color='black', fontweight='bold'
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


# --- 辅助函数：颜色加深/减淡（若需要） ---
def darken_color(color, factor=0.2):
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    darkened = tuple(max(0, int(c * (1 - factor))) for c in rgb)
    return f"#{''.join(f'{c:02x}' for c in darkened)}"

def lighten_color(color, factor=0.2):
    """提亮颜色：保持色相/饱和度，提升亮度"""
    # 提取RGB通道
    rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
    # 提亮（避免超过255）
    lightened = tuple(min(255, int(c * (1 + factor))) for c in rgb)
    # 转回十六进制
    return f"#{''.join(f'{c:02x}' for c in lightened)}"
#  连续胶囊
def plot_layout_new(
        components: List[Dict],
        layout_domain: Tuple[float, float],
        mesh_size: Tuple[int, int],
        save_path: Optional[str] = None
):
    """绘制布局图 连续胶囊"""
    layout_width, layout_height = layout_domain
    mesh_N, mesh_M = mesh_size

    plt.figure(figsize=(6, 6))
    ax = plt.gca()
    ax.set_xlim(0, layout_width)
    ax.set_ylim(0, layout_height)
    ax.set_aspect('equal')
    ax.set_facecolor('#B4C7E7')

    # ax.grid(True, linestyle=':', alpha=0.2, color='#AAAAAA', linewidth=0.5)

    color_palette = [
        "#DBDBDB", "#4170c1", "#424656",
    ] # #4170c1 #4472C4

    for comp in components:
        cx, cy = comp["center"]
        comp_id = comp['id']
        # color = color_palette[comp_id % len(color_palette)]
        # 原始颜色
        base_color = color_palette[comp_id % len(color_palette)]
        # 提亮（factor=0.2~0.3，可调整）
        color = lighten_color(base_color, factor=0.25)
        if comp["shape"] == "rect":
            w, h = comp["width"], comp["height"]
            rect = Rectangle(
                (cx - w / 2, cy - h / 2), w, h,
                facecolor=color, edgecolor='black', linewidth=1, alpha=0.8,
                zorder=2
            )
            ax.add_patch(rect)

        elif comp["shape"] == "circle":
            r = comp["radius"]
            circle = Circle(
                (cx, cy), r,
                facecolor=color, edgecolor='black', linewidth=1, alpha=0.8,
                zorder=2
            )
            ax.add_patch(circle)

        elif comp["shape"] == "capsule":
            length = comp["length"]
            width = comp["width"]
            rotation = comp.get("rotation", 0)
            radius = width / 2

            vertices = []
            codes = []

            if rotation == 0:  # 横向胶囊
                # 计算关键点
                half_length = length / 2
                half_width = width / 2

                # 左半圆中心
                left_center = (cx - half_length + radius, cy)
                # 右半圆中心
                right_center = (cx + half_length - radius, cy)

                # 生成左半圆点（逆时针：从顶部到底部）
                theta_left = np.linspace(np.pi / 2, 3 * np.pi / 2, 30)
                x_left = left_center[0] + radius * np.cos(theta_left)
                y_left = left_center[1] + radius * np.sin(theta_left)

                # 生成右半圆点（逆时针：从底部到顶部）
                theta_right = np.linspace(3 * np.pi / 2, 5 * np.pi / 2, 30)
                x_right = right_center[0] + radius * np.cos(theta_right)
                y_right = right_center[1] + radius * np.sin(theta_right)

                # 构造路径
                vertices = list(zip(np.concatenate([x_left, x_right]),
                                    np.concatenate([y_left, y_right])))
                codes = [Path.MOVETO] + [Path.LINETO] * (len(vertices) - 2) + [Path.CLOSEPOLY]


            else:
                # 纵向胶囊：长轴Y，上下半圆向Y正负方向凸起
                # 中间矩形参数
                rect_height = length - width  # 中间矩形Y高度 = 总长度 - 半圆直径
                rect_half_height = rect_height / 2

                # 中间矩形边界
                x_left = cx - radius
                x_right = cx + radius
                y_bottom_rect = cy - rect_half_height  # 中间矩形下边Y
                y_top_rect = cy + rect_half_height  # 中间矩形上边Y

                # ---------------- 下半圆：向下凸起（Y负方向） ----------------

                # 圆心：中间矩形下边的上方（y_bottom_rect + r）
                # θ范围：π → 2π（左→右，向下凸）
                theta_bottom = np.linspace(np.pi, 2 * np.pi, 50)
                x_bottom = cx + radius * np.cos(theta_bottom)
                y_bottom = (y_bottom_rect + radius) + radius * np.sin(theta_bottom)

                # ---------------- 上半圆：向上凸起（Y正方向） ----------------

                # 圆心：中间矩形上边的下方（y_top_rect - r）
                # θ范围：0 → π（右→左，向上凸）
                theta_top = np.linspace(0, np.pi, 50)
                x_top = cx + radius * np.cos(theta_top)
                y_top = (y_top_rect - radius) + radius * np.sin(theta_top)

                # ---------------- 构造路径：下半圆→矩形左边→上半圆→矩形右边→闭合 ----------------
                vertices = []
                codes = []

                # 下半圆起点：左端点 (x_left, y_bottom_rect + r)
                vertices.append((x_left, y_bottom_rect + radius))
                codes.append(Path.MOVETO)

                # 下半圆其余点（到右端点）
                for x, y in zip(x_bottom[1:], y_bottom[1:]):
                    vertices.append((x, y))
                    codes.append(Path.LINETO)

                # 矩形右边：上半圆右端点Y → 下半圆右端点Y（x_right，垂直连接）
                vertices.append((x_right, y_bottom_rect + radius))
                codes.append(Path.LINETO)

                # 上半圆其余点（到左端点，跳过起点：右端点 (x_right, y_top_rect - r)）
                for x, y in zip(x_top[1:], y_top[1:]):
                    vertices.append((x, y))
                    codes.append(Path.LINETO)

                # 矩形左边：下半圆左端点Y → 上半圆左端点Y（x_left，垂直连接）
                vertices.append((x_left, y_top_rect - radius))
                codes.append(Path.LINETO)

                # 闭合路径
                codes.append(Path.CLOSEPOLY)
                vertices.append(vertices[0])
                #
                # # 绘制胶囊
                # path = Path(vertices, codes)
                # capsule = PathPatch(
                #     path, facecolor=color, edgecolor='black',
                #     linewidth=1, alpha=0.8, zorder=2
                # )
                # ax.add_patch(capsule)

            # 绘制胶囊
            path = Path(vertices, codes)
            capsule = PathPatch(
                path,
                facecolor=color,
                edgecolor='black',
                linewidth=1,
                alpha=0.8,
                zorder=2
            )
            ax.add_patch(capsule)

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        # spine.set_color('#CCCCCC')
        spine.set_color('black')
        spine.set_linewidth(1.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

# def plot_heat_source(
#         source_matrix: np.ndarray,
#         layout_domain: Tuple[float, float],
#         cooling_lines,
#         save_path: Optional[str] = None
# ):
#     """绘制热源矩阵（叠加散热线段）"""
#     plt.figure(figsize=(6, 6))
#     width, height = layout_domain
#
#     # 绘制热源矩阵
#     im = plt.imshow(
#         source_matrix,
#         cmap='hot',
#         aspect='equal',
#         origin='lower',
#         extent=[0, layout_domain[0], 0, layout_domain[1]]
#     )
#
#     # 绘制散热线段（增强可见性）
#     for line in cooling_lines:
#         (x1, y1), (x2, y2) = line["endpoints"]
#         # 双线叠加增强对比
#         plt.plot([x1, x2], [y1, y2], 'k-', linewidth=4)  # 黑色描边
#         plt.plot([x1, x2], [y1, y2], 'w-', linewidth=3)  # 白色主体
#         # 端点标记
#         plt.plot(x1, y1, 'ko', markersize=8)
#         plt.plot(x1, y1, 'wo', markersize=6)
#         plt.plot(x2, y2, 'ko', markersize=8)
#         plt.plot(x2, y2, 'wo', markersize=6)
#
#     # 颜色条、标签等
#     cbar = plt.colorbar(im, label='Heat Flux (W/m²)', shrink=0.8, pad=0.05)
#     cbar.ax.set_ylabel(cbar.ax.get_ylabel(), fontsize=10)
#     plt.xlabel('X (m)', fontsize=12)
#     plt.ylabel('Y (m)', fontsize=12)
#     plt.title('Heat Source Distribution with Cooling Lines', fontsize=14, pad=15)
#
#     # 刻度优化
#     plt.xticks(np.linspace(0, layout_domain[0], 6), fontsize=10)
#     plt.yticks(np.linspace(0, layout_domain[1], 6), fontsize=10)
#
#     # 保存或显示
#     if save_path:
#         plt.tight_layout()
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#         plt.close()
#     else:
#         plt.show()


def plot_sdf(
        sdf_matrix: np.ndarray,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        save_path: Optional[str] = None
):
    """绘制有符号距离场（SDF）"""
    plt.figure(figsize=(8, 6))
    # 蓝-白-红配色：内部（负）-边界（0）-外部（正）
    im = plt.imshow(
        sdf_matrix,
        cmap='bwr',
        aspect='auto',
        origin='lower',
        extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
        vmin=-0.02,  # 距离范围（根据布局域调整）
        vmax=0.02
    )
    cbar = plt.colorbar(im)
    cbar.set_label('Signed Distance (m)')
    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.title('Signed Distance Field (SDF)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_temperature_field(
        temp_matrix: np.ndarray,  # 256×256插值后的矩阵
        x_range: Tuple[float, float],  # 实际x坐标范围
        y_range: Tuple[float, float],  # 实际y坐标范围
        save_path: Optional[str] = None
):
    """绘制插值后的温度场（使用实际坐标范围）"""
    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        temp_matrix,
        cmap='jet',  # plasma viridis magma cividis inferno
        aspect='auto',
        origin='lower',
        extent=[x_range[0], x_range[1], y_range[0], y_range[1]]  # 基于实际坐标
    )

    cbar = plt.colorbar(im)
    cbar.set_label('Temperature (K)')
    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.title('2D Temperature Field')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        # print(f"温度场图已保存至: {save_path}")
        plt.close()
    else:
        plt.show()
        plt.close()

# def plot_temperature_field(
#         temp_matrix: np.ndarray,  # 256×256温度矩阵（行→Y，列→X）
#         x_range: Tuple[float, float],  # 实际坐标范围（示例：0-0.1m）
#         y_range: Tuple[float, float],
#         save_path: Optional[str] = None,
# ):
#     """
#     核心修复： 等温线
#     1. 自动适配数据范围，生成细密levels
#     2. 替换色标为turbo，增强区分度
#     3. 确保色标与图像等高（通过make_axes_locatable）
#     """
#     # 1. 计算数据范围，生成1K间隔的levels（步长0.2是为了更细密，可根据需求调整）
#     temp_min = temp_matrix.min()
#     temp_max = temp_matrix.max()
#     levels = np.arange(
#         np.floor(temp_min),
#         np.ceil(temp_max) + 0.2,  # 确保覆盖最大值
#         0.2
#     )
#
#     # 2. 生成坐标网格
#     x = np.linspace(x_range[0], x_range[1], temp_matrix.shape[1])
#     y = np.linspace(y_range[0], y_range[1], temp_matrix.shape[0])
#     X, Y = np.meshgrid(x, y)
#
#     # 3. 方形画布+等比例坐标轴
#     fig, ax = plt.subplots(figsize=(8, 6))
#     ax.set_aspect('equal', adjustable='box')
#
#     # 4. 绘制填充等高线
#     cf = ax.contourf(
#         X, Y, temp_matrix,
#         levels=levels,
#         cmap='turbo',
#     )
#
#     # 5. 色标优化：通过分割轴确保与图像等高
#     divider = make_axes_locatable(ax)  # 分割主坐标轴
#     # 在主轴右侧添加色标轴，宽度占6%，间距0.02（可微调）
#     cax = divider.append_axes("right", size="6%", pad=0.1)
#     cbar = fig.colorbar(cf, cax=cax)  # 色标绑定到cax
#     cbar.ax.tick_params(labelsize=8)
#     cbar.set_ticks(levels[::5])  # 每隔5个刻度标一次，避免拥挤
#     # 6. 极简布局（聚焦温度场，隐藏干扰元素）
#     ax.set_xlabel(None)
#     ax.set_ylabel(None)
#     ax.set_xticks([])  # 隐藏刻度
#     ax.set_yticks([])  # 隐藏刻度
#     # 隐藏黑色坐标轴边框（脊柱）
#     for spine in ax.spines.values():
#         spine.set_visible(False)  # 完全隐藏四个方向的边框
#     plt.tight_layout()
#
#     # 7. 保存/显示
#     if save_path:
#         plt.savefig(save_path, dpi=600, bbox_inches='tight')
#         plt.close()
#     else:
#         plt.show()
#         plt.close()
def plot_heat_source(
        source_matrix: np.ndarray,
        layout_domain: Tuple[float, float],
        cooling_lines: List[Dict],
        save_path: Optional[str] = None
):
    """绘制热源矩阵（叠加散热线段）- 逻辑不变，适配从JSON加载的线段格式"""
    plt.figure(figsize=(6, 6))
    domain_width, domain_height = layout_domain

    # 绘制热源矩阵
    im = plt.imshow(
        source_matrix,
        cmap='hot',
        aspect='equal',
        origin='lower',
        extent=[0, domain_width, 0, domain_height]
    )

    # 绘制散热线段（逻辑不变，兼容JSON加载的endpoints格式）
    for idx, line in enumerate(cooling_lines, 1):
        # 从JSON加载的endpoints是列表，转为元组（与函数原逻辑兼容）
        (x1, y1), (x2, y2) = tuple(line["endpoints"][0]), tuple(line["endpoints"][1])
        # 双线叠加增强对比
        plt.plot([x1, x2], [y1, y2], 'k-', linewidth=4, alpha=0.8)
        plt.plot([x1, x2], [y1, y2], 'w-', linewidth=3, alpha=0.9)
        # 端点标记（第一条线显示图例）
        if idx == 1:
            plt.plot(x1, y1, 'ko', markersize=8)
            plt.plot(x1, y1, 'wo', markersize=6)
            plt.plot(x2, y2, 'ko', markersize=8)
            plt.plot(x2, y2, 'wo', markersize=6)
        else:
            plt.plot(x1, y1, 'ko', markersize=8)
            plt.plot(x1, y1, 'wo', markersize=6)
            plt.plot(x2, y2, 'ko', markersize=8)
            plt.plot(x2, y2, 'wo', markersize=6)

    # 颜色条、标签等
    cbar = plt.colorbar(im, label='Heat Flux (W/m²)', shrink=0.8, pad=0.05)
    cbar.ax.set_ylabel(cbar.ax.get_ylabel(), fontsize=10)
    plt.xlabel('X (m)', fontsize=12)
    plt.ylabel('Y (m)', fontsize=12)
    plt.title('Heat Source Distribution with Cooling Lines', fontsize=14, pad=15)

    # 刻度优化
    plt.xticks(np.linspace(0, domain_width, 6), fontsize=10)
    plt.yticks(np.linspace(0, domain_height, 6), fontsize=10)

    # 保存或显示（高分辨率）
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()

def visualize_cooling_only(
        layout_domain: Tuple[float, float],
        boundary_conditions: List[List[List[float]]],
        save_path: Optional[str] = None,
        line_color: str = 'red',
        line_width: int = 8
):
    """仅可视化散热窗口（单个图）"""
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    ax.set_xlim(0, layout_domain[0])
    ax.set_ylim(0, layout_domain[1])
    ax.set_aspect('equal')
    ax.set_title("Cooling Windows (Boundary Conditions)")
    ax.set_xlabel("X Coordinate (m)")
    ax.set_ylabel("Y Coordinate (m)")

    # 绘制散热窗口线段
    for i, seg in enumerate(boundary_conditions):
        (x1, y1), (x2, y2) = seg
        ax.plot(
            [x1, x2], [y1, y2],
            color=line_color,
            linewidth=line_width,
            label=f'Cooling Window {i + 1}' if i == 0 else ""
        )

    ax.legend(loc='upper right')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"散热窗口图已保存至：{save_path}")
    else:
        plt.show()
    plt.close()


def compute_sdf(components: List[Dict], grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """计算有符号距离场（SDF），支持胶囊旋转"""
    sdf = np.full_like(grid_x, np.inf)
    h, w = grid_x.shape
    points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

    for comp in components:
        shape = comp["shape"]
        cx, cy = comp["center"]

        if shape == "rect":
            w_rect, h_rect = comp["width"], comp["height"]
            x_min, x_max = cx - w_rect / 2, cx + w_rect / 2
            y_min, y_max = cy - h_rect / 2, cy + h_rect / 2

            dx = np.max([x_min - points[:, 0], points[:, 0] - x_max, np.zeros_like(points[:, 0])], axis=0)
            dy = np.max([y_min - points[:, 1], points[:, 1] - y_max, np.zeros_like(points[:, 1])], axis=0)
            dist = np.sqrt(dx ** 2 + dy ** 2)

            inside = (points[:, 0] >= x_min) & (points[:, 0] <= x_max) & \
                     (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
            dist[inside] = -np.min([
                points[:, 0][inside] - x_min,
                x_max - points[:, 0][inside],
                points[:, 1][inside] - y_min,
                y_max - points[:, 1][inside]
            ], axis=0)

        elif shape == "circle":
            r = comp["radius"]
            dist = cdist(points, [[cx, cy]]).ravel() - r

        elif shape == "capsule":
            length = comp["length"]
            width = comp["width"]
            rotation = comp.get("rotation", 0)  # 0=横向(X轴), 90=纵向(Y轴)
            r = width / 2
            rect_len = length - width  # 中间矩形长度

            if rotation == 0:
                p1 = np.array([cx - rect_len / 2, cy])
                p2 = np.array([cx + rect_len / 2, cy])
            elif rotation == 90:
                p1 = np.array([cx, cy - rect_len / 2])
                p2 = np.array([cx, cy + rect_len / 2])
            else:
                raise ValueError(f"不支持的旋转角度: {rotation}")

            vec = p2 - p1
            t = np.clip(((points - p1) @ vec) / (vec @ vec + 1e-8), 0, 1)
            closest = p1 + t[:, None] * vec
            dist_line = np.linalg.norm(points - closest, axis=1) - r

            dist_circle1 = cdist(points, [p1]).ravel() - r
            dist_circle2 = cdist(points, [p2]).ravel() - r
            dist = np.min([dist_line, dist_circle1, dist_circle2], axis=0)

        else:
            raise ValueError(f"不支持的形状: {shape}")

        sdf = np.min([sdf, dist.reshape(h, w)], axis=0)

    return sdf


def compute_cooling_mask(cooling_lines: List[Dict], grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """计算散热线段掩码"""
    mask = np.zeros_like(grid_x, dtype=np.uint8)
    h, w = grid_x.shape
    grid_points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

    for line in cooling_lines:
        (x1, y1), (x2, y2) = line["endpoints"]
        line_geom = LineString([(x1, y1), (x2, y2)])

        step_x = (grid_x.max() - grid_x.min()) / (w - 1)
        step_y = (grid_y.max() - grid_y.min()) / (h - 1)
        max_dist = np.mean([step_x, step_y]) / 2

        for i, (x, y) in enumerate(grid_points):
            dist = line_geom.distance(LineString([(x, y), (x, y)]))
            if dist <= max_dist:
                mask.flat[i] = 1

    return mask

