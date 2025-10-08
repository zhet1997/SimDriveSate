# # import json
# # import numpy as np
# # from matplotlib.patches import Rectangle, Circle, PathPatch
# # from matplotlib.path import Path
# # import matplotlib.pyplot as plt
# # from typing import List, Dict, Optional, Tuple
# # import os
# #
# #
# # def plot_layout(
# #         components: List[Dict],
# #         layout_domain: Tuple[float, float],
# #         mesh_size: Tuple[int, int],
# #         save_path: Optional[str] = None
# # ):
# #     """绘制学术论文风格的布局图，使用专业配色方案"""
# #     layout_width, layout_height = layout_domain
# #     mesh_N, mesh_M = mesh_size
# #
# #     # 创建图形，设置适合论文的尺寸
# #     plt.figure(figsize=(6, 6))
# #     ax = plt.gca()
# #     ax.set_xlim(0, layout_width)
# #     ax.set_ylim(0, layout_height)
# #     ax.set_aspect('equal')
# #
# #     # 学术论文风格的浅灰色背景
# #     ax.set_facecolor('#F8F9FA')
# #
# #     # 学术论文专业配色方案（来自Nature、Science等期刊常用配色）
# #     shape_colors = {
# #         "rect": "#2E86AB",  # 深蓝色 - 专业稳重
# #         "circle": "#A23B72",  # 深紫红色 - 对比明显
# #         "capsule": "#F18F01"  # 橙色 - 突出显示
# #     }
# #
# #     # 先绘制所有元件
# #     for comp in components:
# #         cx, cy = comp["center"]
# #         shape = comp["shape"]
# #         color = shape_colors[shape]
# #
# #         if shape == "rect":
# #             w, h = comp["width"], comp["height"]
# #             rect = Rectangle(
# #                 (cx - w / 2, cy - h / 2), w, h,
# #                 facecolor=color, edgecolor='black', linewidth=0.8,
# #                 alpha=0.8, zorder=2
# #             )
# #             ax.add_patch(rect)
# #
# #         elif shape == "circle":
# #             r = comp["radius"]
# #             circle = Circle(
# #                 (cx, cy), r,
# #                 facecolor=color, edgecolor='black', linewidth=0.8,
# #                 alpha=0.8, zorder=2
# #             )
# #             ax.add_patch(circle)
# #
# #         elif shape == "capsule":
# #             length = comp["length"]
# #             width = comp["width"]
# #             rotation = comp.get("rotation", 0)
# #             radius = width / 2
# #
# #             vertices = []
# #             codes = []
# #
# #             if rotation == 0:  # 横向胶囊
# #                 half_length = length / 2
# #                 left_center = (cx - half_length + radius, cy)
# #                 right_center = (cx + half_length - radius, cy)
# #
# #                 theta_left = np.linspace(np.pi / 2, 3 * np.pi / 2, 30)
# #                 x_left = left_center[0] + radius * np.cos(theta_left)
# #                 y_left = left_center[1] + radius * np.sin(theta_left)
# #
# #                 theta_right = np.linspace(3 * np.pi / 2, 5 * np.pi / 2, 30)
# #                 x_right = right_center[0] + radius * np.cos(theta_right)
# #                 y_right = right_center[1] + radius * np.sin(theta_right)
# #
# #                 vertices = list(zip(np.concatenate([x_left, x_right]),
# #                                     np.concatenate([y_left, y_right])))
# #                 codes = [Path.MOVETO] + [Path.LINETO] * (len(vertices) - 2) + [Path.CLOSEPOLY]
# #
# #             else:  # 纵向胶囊
# #                 rect_height = length - width
# #                 rect_half_height = rect_height / 2
# #                 x_left = cx - radius
# #                 x_right = cx + radius
# #                 y_bottom_rect = cy - rect_half_height
# #                 y_top_rect = cy + rect_half_height
# #
# #                 theta_bottom = np.linspace(np.pi, 2 * np.pi, 50)
# #                 x_bottom = cx + radius * np.cos(theta_bottom)
# #                 y_bottom = (y_bottom_rect + radius) + radius * np.sin(theta_bottom)
# #
# #                 theta_top = np.linspace(0, np.pi, 50)
# #                 x_top = cx + radius * np.cos(theta_top)
# #                 y_top = (y_top_rect - radius) + radius * np.sin(theta_top)
# #
# #                 vertices = []
# #                 codes = []
# #                 vertices.append((x_left, y_bottom_rect + radius))
# #                 codes.append(Path.MOVETO)
# #
# #                 for x, y in zip(x_bottom[1:], y_bottom[1:]):
# #                     vertices.append((x, y))
# #                     codes.append(Path.LINETO)
# #
# #                 vertices.append((x_right, y_bottom_rect + radius))
# #                 codes.append(Path.LINETO)
# #
# #                 for x, y in zip(x_top[1:], y_top[1:]):
# #                     vertices.append((x, y))
# #                     codes.append(Path.LINETO)
# #
# #                 vertices.append((x_left, y_top_rect - radius))
# #                 codes.append(Path.LINETO)
# #                 codes.append(Path.CLOSEPOLY)
# #                 vertices.append(vertices[0])
# #
# #             path = Path(vertices, codes)
# #             capsule = PathPatch(
# #                 path,
# #                 facecolor=color,
# #                 edgecolor='black',
# #                 linewidth=0.8,
# #                 alpha=0.8,
# #                 zorder=2
# #             )
# #             ax.add_patch(capsule)
# #
# #     # 设置坐标轴，学术论文通常显示坐标轴
# #     ax.set_xlabel('Width (m)', fontsize=12, fontname='Arial')
# #     ax.set_ylabel('Height (m)', fontsize=12, fontname='Arial')
# #
# #     # 设置刻度
# #     ax.tick_params(axis='both', which='major', labelsize=10)
# #
# #     # 设置边框
# #     for spine in ax.spines.values():
# #         spine.set_color('black')
# #         spine.set_linewidth(0.8)
# #
# #     # 添加网格线，增强学术感
# #     ax.grid(True, color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
# #
# #     plt.tight_layout()
# #     if save_path:
# #         # 保存为高分辨率图像，适合论文出版
# #         plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
# #     else:
# #         plt.show()
# #     plt.close()
# #
# #
# # def visualize_layout(json_path: str, save_path: Optional[str] = None):
# #     """从JSON文件读取数据并可视化布局"""
# #     with open(json_path, 'r') as f:
# #         data = json.load(f)
# #
# #     layout_domain = tuple(data["layout_domain"])
# #     components = data["components"]
# #     mesh_size = (10, 10)
# #
# #     if save_path:
# #         dir_path = os.path.dirname(save_path)
# #         if dir_path and not os.path.exists(dir_path):
# #             os.makedirs(dir_path, exist_ok=True)
# #
# #     plot_layout(
# #         components=components,
# #         layout_domain=layout_domain,
# #         mesh_size=mesh_size,
# #         save_path=save_path
# #     )
# #
# #
# # # 执行可视化
# # json_file_path = "./heat_dataset_new_new/sample_0001/sample_info.json"
# # save_path = './fig/layout_result3.png'
# # visualize_layout(json_file_path, save_path=save_path)
# import json
# import numpy as np
# from matplotlib.patches import Rectangle, Circle, PathPatch
# from matplotlib.path import Path
# import matplotlib.pyplot as plt
# from typing import List, Dict, Optional, Tuple
# import os
#
#
# def plot_layout_academic(
#         components: List[Dict],
#         layout_domain: Tuple[float, float],
#         mesh_size: Tuple[int, int],
#         save_path: Optional[str] = None
# ):
#     """学术论文风格布局图（高区分度、印刷友好配色）"""
#     layout_width, layout_height = layout_domain
#     mesh_N, mesh_M = mesh_size
#
#     plt.figure(figsize=(6, 6))
#     ax = plt.gca()
#     ax.set_xlim(0, layout_width)
#     ax.set_ylim(0, layout_height)
#     ax.set_aspect('equal')
#     ax.set_facecolor('white')  # 学术图经典白色背景，突出图形
#
#     # 【学术级配色】采用ColorBrewer Set1（高区分度、印刷/色盲友好）
#     shape_colors = {
#         "rect": "#377EB8",  # 矩形 → 深蓝色（专业且易与其他形状区分）
#         "circle": "#E41A1C",  # 圆形 → 红色（醒目，视觉焦点明确）
#         "capsule": "#4DAF4A"  # 胶囊 → 绿色（与蓝/红形成清晰色彩对比）
#     }
#
#     for comp in components:
#         cx, cy = comp["center"]
#         shape = comp["shape"]
#
#         base_color = shape_colors[shape]
#         edge_color = 'black'  # 黑色边框，印刷时轮廓清晰
#
#         if shape == "rect":
#             w, h = comp["width"], comp["height"]
#             rect = Rectangle(
#                 (cx - w / 2, cy - h / 2), w, h,
#                 facecolor=base_color, edgecolor=edge_color, linewidth=1,
#                 alpha=0.8, zorder=2
#             )
#             ax.add_patch(rect)
#
#         elif shape == "circle":
#             r = comp["radius"]
#             circle = Circle(
#                 (cx, cy), r,
#                 facecolor=base_color, edgecolor=edge_color, linewidth=1,
#                 alpha=0.8, zorder=2
#             )
#             ax.add_patch(circle)
#
#         elif shape == "capsule":
#             length = comp["length"]
#             width = comp["width"]
#             rotation = comp.get("rotation", 0)
#             radius = width / 2
#
#             vertices = []
#             codes = []
#
#             if rotation == 0:  # 横向胶囊
#                 half_length = length / 2
#                 left_center = (cx - half_length + radius, cy)
#                 right_center = (cx + half_length - radius, cy)
#
#                 theta_left = np.linspace(np.pi / 2, 3 * np.pi / 2, 30)
#                 x_left = left_center[0] + radius * np.cos(theta_left)
#                 y_left = left_center[1] + radius * np.sin(theta_left)
#
#                 theta_right = np.linspace(3 * np.pi / 2, 5 * np.pi / 2, 30)
#                 x_right = right_center[0] + radius * np.cos(theta_right)
#                 y_right = right_center[1] + radius * np.sin(theta_right)
#
#                 vertices = list(zip(np.concatenate([x_left, x_right]),
#                                     np.concatenate([y_left, y_right])))
#                 codes = [Path.MOVETO] + [Path.LINETO] * (len(vertices) - 2) + [Path.CLOSEPOLY]
#
#             else:  # 纵向胶囊
#                 rect_height = length - width
#                 rect_half_height = rect_height / 2
#                 x_left = cx - radius
#                 x_right = cx + radius
#                 y_bottom_rect = cy - rect_half_height
#                 y_top_rect = cy + rect_half_height
#
#                 theta_bottom = np.linspace(np.pi, 2 * np.pi, 50)
#                 x_bottom = cx + radius * np.cos(theta_bottom)
#                 y_bottom = (y_bottom_rect + radius) + radius * np.sin(theta_bottom)
#
#                 theta_top = np.linspace(0, np.pi, 50)
#                 x_top = cx + radius * np.cos(theta_top)
#                 y_top = (y_top_rect - radius) + radius * np.sin(theta_top)
#
#                 vertices = []
#                 codes = []
#                 vertices.append((x_left, y_bottom_rect + radius))
#                 codes.append(Path.MOVETO)
#
#                 for x, y in zip(x_bottom[1:], y_bottom[1:]):
#                     vertices.append((x, y))
#                     codes.append(Path.LINETO)
#
#                 vertices.append((x_right, y_bottom_rect + radius))
#                 codes.append(Path.LINETO)
#
#                 for x, y in zip(x_top[1:], y_top[1:]):
#                     vertices.append((x, y))
#                     codes.append(Path.LINETO)
#
#                 vertices.append((x_left, y_top_rect - radius))
#                 codes.append(Path.LINETO)
#                 codes.append(Path.CLOSEPOLY)
#                 vertices.append(vertices[0])
#
#             path = Path(vertices, codes)
#             capsule = PathPatch(
#                 path,
#                 facecolor=base_color,
#                 edgecolor=edge_color,
#                 linewidth=1,
#                 alpha=0.8,
#                 zorder=2
#             )
#             ax.add_patch(capsule)
#
#     # 隐藏刻度，保持学术图简洁性
#     ax.set_xticks([])
#     ax.set_yticks([])
#
#     # 黑色细边框，印刷时轮廓清晰
#     for spine in ax.spines.values():
#         spine.set_color('black')
#         spine.set_linewidth(0.8)
#
#     plt.tight_layout()
#     if save_path:
#         plt.savefig(save_path, dpi=600, bbox_inches='tight')  # 600DPI保证印刷清晰度
#     else:
#         plt.show()
#     plt.close()
#
#
# def visualize_layout_academic(json_path: str, save_path: Optional[str] = None):
#     """从JSON读取并生成学术风格布局图"""
#     with open(json_path, 'r') as f:
#         data = json.load(f)
#
#     layout_domain = tuple(data["layout_domain"])
#     components = data["components"]
#     mesh_size = (10, 10)
#
#     if save_path:
#         dir_path = os.path.dirname(save_path)
#         if dir_path and not os.path.exists(dir_path):
#             os.makedirs(dir_path, exist_ok=True)
#
#     plot_layout_academic(
#         components=components,
#         layout_domain=layout_domain,
#         mesh_size=mesh_size,
#         save_path=save_path
#     )
#
#
# # ------------------- 执行可视化 -------------------
# json_file_path = "./heat_dataset_new_new/sample_0001/sample_info.json"
# save_path = './fig/academic_layout4.png'  # 保存为高清晰度论文插图
# visualize_layout_academic(json_file_path, save_path=save_path)
import json
import numpy as np
from matplotlib.patches import Rectangle, Circle, PathPatch
from matplotlib.path import Path
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
import os


def plot_layout_morandi(
        components: List[Dict],
        layout_domain: Tuple[float, float],
        mesh_size: Tuple[int, int],
        save_path: Optional[str] = None
):
    """莫兰迪色系学术布局图（低饱和·高协调·形状区分）"""
    layout_width, layout_height = layout_domain
    mesh_N, mesh_M = mesh_size

    plt.figure(figsize=(6, 6))
    ax = plt.gca()
    ax.set_xlim(0, layout_width)
    ax.set_ylim(0, layout_height)
    ax.set_aspect('equal')
    ax.set_facecolor('#F5F5F5')  # 极浅灰背景，替代纯白更柔和

    # 【莫兰迪配色】低饱和+同色调层次（印刷/屏幕均友好）
    shape_colors = {
        "rect": "#9BBAD9",  # 矩形 → 灰蓝色（柔和且专业）
        "circle": "#D9B8C4",  # 圆形 → 灰粉色（与蓝形成冷暖对比）
        "capsule": "#A9C4A9"  # 胶囊 → 灰绿色（自然协调，区分度足）
    }

    for comp in components:
        cx, cy = comp["center"]
        shape = comp["shape"]

        base_color = shape_colors[shape]
        edge_color = '#555555'  # 深灰边框，替代纯黑更柔和

        if shape == "rect":
            w, h = comp["width"], comp["height"]
            rect = Rectangle(
                (cx - w / 2, cy - h / 2), w, h,
                facecolor=base_color, edgecolor=edge_color, linewidth=0.8,
                alpha=0.9, zorder=2
            )
            ax.add_patch(rect)

        elif shape == "circle":
            r = comp["radius"]
            circle = Circle(
                (cx, cy), r,
                facecolor=base_color, edgecolor=edge_color, linewidth=0.8,
                alpha=0.9, zorder=2
            )
            ax.add_patch(circle)

        elif shape == "capsule":
            length = comp["length"]
            width = comp["width"]
            rotation = comp.get("rotation", 0)
            radius = width / 2

            vertices = []
            codes = []

            if rotation == 0:  # 横向胶囊
                half_length = length / 2
                left_center = (cx - half_length + radius, cy)
                right_center = (cx + half_length - radius, cy)

                theta_left = np.linspace(np.pi / 2, 3 * np.pi / 2, 30)
                x_left = left_center[0] + radius * np.cos(theta_left)
                y_left = left_center[1] + radius * np.sin(theta_left)

                theta_right = np.linspace(3 * np.pi / 2, 5 * np.pi / 2, 30)
                x_right = right_center[0] + radius * np.cos(theta_right)
                y_right = right_center[1] + radius * np.sin(theta_right)

                vertices = list(zip(np.concatenate([x_left, x_right]),
                                    np.concatenate([y_left, y_right])))
                codes = [Path.MOVETO] + [Path.LINETO] * (len(vertices) - 2) + [Path.CLOSEPOLY]

            else:  # 纵向胶囊
                rect_height = length - width
                rect_half_height = rect_height / 2
                x_left = cx - radius
                x_right = cx + radius
                y_bottom_rect = cy - rect_half_height
                y_top_rect = cy + rect_half_height

                theta_bottom = np.linspace(np.pi, 2 * np.pi, 50)
                x_bottom = cx + radius * np.cos(theta_bottom)
                y_bottom = (y_bottom_rect + radius) + radius * np.sin(theta_bottom)

                theta_top = np.linspace(0, np.pi, 50)
                x_top = cx + radius * np.cos(theta_top)
                y_top = (y_top_rect - radius) + radius * np.sin(theta_top)

                vertices = []
                codes = []
                vertices.append((x_left, y_bottom_rect + radius))
                codes.append(Path.MOVETO)

                for x, y in zip(x_bottom[1:], y_bottom[1:]):
                    vertices.append((x, y))
                    codes.append(Path.LINETO)

                vertices.append((x_right, y_bottom_rect + radius))
                codes.append(Path.LINETO)

                for x, y in zip(x_top[1:], y_top[1:]):
                    vertices.append((x, y))
                    codes.append(Path.LINETO)

                vertices.append((x_left, y_top_rect - radius))
                codes.append(Path.LINETO)
                codes.append(Path.CLOSEPOLY)
                vertices.append(vertices[0])

            path = Path(vertices, codes)
            capsule = PathPatch(
                path,
                facecolor=base_color,
                edgecolor=edge_color,
                linewidth=0.8,
                alpha=0.9,
                zorder=2
            )
            ax.add_patch(capsule)

    # 隐藏刻度，保持学术简洁性
    ax.set_xticks([])
    ax.set_yticks([])

    # 深灰细边框，印刷清晰且柔和
    for spine in ax.spines.values():
        spine.set_color('#555555')
        spine.set_linewidth(0.8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')  # 高DPI保证印刷
    else:
        plt.show()
    plt.close()


def visualize_layout_morandi(json_path: str, save_path: Optional[str] = None):
    """从JSON读取并生成莫兰迪风格布局图"""
    with open(json_path, 'r') as f:
        data = json.load(f)

    layout_domain = tuple(data["layout_domain"])
    components = data["components"]
    mesh_size = (10, 10)

    if save_path:
        dir_path = os.path.dirname(save_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)

    plot_layout_morandi(
        components=components,
        layout_domain=layout_domain,
        mesh_size=mesh_size,
        save_path=save_path
    )


# ------------------- 执行可视化 -------------------
json_file_path = "./heat_dataset_new_new/sample_0001/sample_info.json"
save_path = './fig/morandi_layout.png'  # 保存为莫兰迪风格插图
visualize_layout_morandi(json_file_path, save_path=save_path)