"""温度场求解器（支持外部控制u0和tolerance）"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from typing import List, Tuple, Dict, Optional

module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
sys.path.append(module_dir)
module_dir_dir = "/data/zxr/inr/SimDriveSate"
sys.path.append(module_dir_dir)

from fenicsx_solver import run_solver
from utils import plot_temperature_field, plot_heat_source, plot_layout

class TemperatureFieldSolver:
    """温度场求解器（支持外部控制u0和tolerance）"""
    def __init__(self,
                 layout_domain: Tuple[float, float],  # 布局域尺寸 (width, height)
                 mesh_size: Tuple[int, int],         # 网格尺寸 (N×M)
                 u0: float = 298.0,                  # 边界温度
                 tolerance: float = 1e-8             # 数值容差
                 ):
        # 布局域和网格参数
        self.layout_width, self.layout_height = layout_domain
        self.mesh_N, self.mesh_M = mesh_size
        self.grid_width = self.layout_width / self.mesh_M
        self.grid_height = self.layout_height / self.mesh_N
        self.total_nodes = (self.mesh_N + 1, self.mesh_M + 1)

        self.u0 = u0  # 边界温度
        self.tolerance = tolerance  # 数值计算容差

        # 存储计算结果
        self.source_matrix = None
        self.temperature_field = None
        self.function_space = None
        self.boundary_conditions = []

    def set_boundary_conditions(self, bcs: List[Tuple[Tuple[float, float], Tuple[float, float]]]):
        self.boundary_conditions = bcs
        return self

    def generate_source_matrix(self, heat_sources: List[Dict]) -> np.ndarray:
        """生成热源矩阵
        参数:
            heat_sources: 热源列表，每个热源为字典，格式：
                - 矩形: {"shape": "rect", "center": (x,y), "width": w, "height": h, "power": p}
                - 圆形: {"shape": "circle", "center": (x,y), "radius": r, "power": p}
                - 胶囊型: {"shape": "capsule", "center": (x,y), "length": l, "width": w,
                          "power": p, "rotation": 0或90}  # 新增rotation参数，0为横向，90为纵向
        返回:
            热源矩阵F (shape: (ny, nx))
        """
        # 初始化热源矩阵（基于类初始化的节点数/网格数
        F = np.zeros(self.total_nodes, dtype=np.float64)  # 形状: (ny+1, nx+1)
        # 生成坐标网格（直接用类中布局域和网格参数）
        x_coords = np.linspace(0, self.layout_width, self.mesh_M + 1)
        y_coords = np.linspace(0, self.layout_height, self.mesh_N + 1)
        X, Y = np.meshgrid(x_coords, y_coords, indexing='xy')

        # 遍历热源，生成掩码并赋值
        for source in heat_sources:
            shape = source["shape"]
            cx, cy = source["center"]
            power = source["power"]
            tol = self.tolerance  # 直接用类中定义的容差

            if shape == "rect":
                w, h = source["width"], source["height"]
                mask = (X >= cx - w / 2 + tol) & (X <= cx + w / 2 - tol) & \
                       (Y >= cy - h / 2 + tol) & (Y <= cy + h / 2 - tol)

            elif shape == "circle":
                r = source["radius"]
                mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2 + tol

            elif shape == "capsule":
                length, width = source["length"], source["width"]
                rotation = source.get("rotation", 0)  # 获取旋转角度，默认0度（横向）
                radius = width / 2
                rect_len = length - width

                if rotation == 0:
                    # 横向：长轴沿X轴（原有逻辑）
                    # 中间矩形
                    rect_mask = (X >= cx - rect_len / 2 + tol) & (X <= cx + rect_len / 2 - tol) & \
                                (Y >= cy - radius + tol) & (Y <= cy + radius - tol)
                    # 两端半圆
                    left_mask = (X <= cx - rect_len / 2 + tol) & \
                                ((X - (cx - rect_len / 2)) ** 2 + (Y - cy) ** 2 <= radius ** 2 + tol)
                    right_mask = (X >= cx + rect_len / 2 - tol) & \
                                 ((X - (cx + rect_len / 2)) ** 2 + (Y - cy) ** 2 <= radius ** 2 + tol)
                    mask = rect_mask | left_mask | right_mask

                elif rotation == 90:
                    # 纵向：长轴沿Y轴（新增逻辑）
                    # 中间矩形（沿Y轴延伸）
                    rect_mask = (X >= cx - radius + tol) & (X <= cx + radius - tol) & \
                                (Y >= cy - rect_len / 2 + tol) & (Y <= cy + rect_len / 2 - tol)
                    # 两端半圆（上下分布）
                    bottom_mask = (Y <= cy - rect_len / 2 + tol) & \
                                  ((X - cx) ** 2 + (Y - (cy - rect_len / 2)) ** 2 <= radius ** 2 + tol)
                    top_mask = (Y >= cy + rect_len / 2 - tol) & \
                               ((X - cx) ** 2 + (Y - (cy + rect_len / 2)) ** 2 <= radius ** 2 + tol)
                    mask = rect_mask | bottom_mask | top_mask

                else:
                    raise ValueError(f"不支持的旋转角度: {rotation}，仅支持0和90度")

            else:
                raise ValueError(f"不支持的形状: {shape}")

            F[mask] = power  # 赋值功率

        self.source_matrix = F
        return F

    def solve(self) -> Tuple[np.ndarray, object]:
        if self.source_matrix is None:
            raise RuntimeError("请先调用generate_source_matrix生成热源矩阵")

        u_sol, V = run_solver(
            ndim=2,
            length_x=self.layout_width,
            length_y=self.layout_height,
            bcs=self.boundary_conditions,
            u0=self.u0,
            nx=self.mesh_M,
            ny=self.mesh_N,
            F=self.source_matrix
        )

        self.temperature_field = u_sol
        self.function_space = V
        return u_sol, V

if __name__ == "__main__":
    # 1. 定义布局参数（与SeqLS一致）
    layout_domain = (0.1, 0.08)  # (width, height) = (x方向长度, y方向长度)
    mesh_size = (256, 256)      # (N, M) = (y方向网格数, x方向网格数)
    u0 = 305  # 边界温度

    # 2. 创建温度场求解器实例
    temp_solver = TemperatureFieldSolver(
        layout_domain=layout_domain,
        mesh_size=mesh_size,
        u0=u0  # 边界温度作为初始化参数传入
    )

    # 3. 设置边界条件（即散热线段，用于可视化）
    cooling_lines = [
        {"endpoints": [(0.03, 0.0), (0.04, 0.0)]},  # 底部边界线段
        # {"endpoints": [(0.0, 0.01), (0.0, 0.02)]}   # 左侧边界线段
    ]
    # 传递给求解器用于计算
    bcs = [line["endpoints"] for line in cooling_lines]
    temp_solver.set_boundary_conditions(bcs)

    # heat_sources = [
    #     {"id": 1, "shape": "capsule", "length": 0.033, "width": 0.01, "rotation": 90, "power": 5000,
    #      "center": (0.04, 0.032)},
    #     {"id": 0, "shape": "capsule", "length": 0.04, "width": 0.01, "rotation": 0, "power": 6000,
    #      "center": (0.03, 0.06)},
    #     {"id": 1, "shape": "capsule", "length": 0.05, "width": 0.01, "rotation": 90, "power": 9000,
    #      "center": (0.018, 0.031)},
    #     # {"id": 0, "shape": "rect", "width": 0.02, "height": 0.01, "power": 8000, "center": (0.06, 0.04)},
    #     # {"id": 1, "shape": "rect", "height": 0.01, "width": 0.02, "power": 4000, "center": (0.058, 0.011)},
    #     {"id": 0, "shape": "circle", "radius": 0.007, "power": 9000, "center": (0.032, 0.012)},
    #     # {"id": 1, "shape": "circle", "radius": 0.007, "power": 10000, "center": (0.06, 0.06)},
    # ]
    heat_sources = [
        # 左侧区域（纵向分布）
        {"id": 0, "shape": "capsule", "length": 0.04, "width": 0.01, "rotation": 90, "power": 4000,
         "center": (0.03, 0.04)},
        # 左侧中部长胶囊
        {"id": 2, "shape": "capsule", "length": 0.035, "width": 0.01, "rotation": 90, "power": 7000,
         "center": (0.015, 0.04)},  # 左边缘短胶囊（与id0间距0.01，无重叠）
        {"id": 5, "shape": "circle", "radius": 0.007, "power": 5000, "center": (0.024, 0.01)},  # 左下圆形（与id0底部间距0.013）

        # 右侧区域（横向分布）
        {"id": 3, "shape": "rect", "width": 0.02, "height": 0.01, "power": 8000, "center": (0.07, 0.05)},  # 右侧上矩形
        {"id": 4, "shape": "rect", "width": 0.01, "height": 0.02, "power": 5000, "center": (0.07, 0.015)},
        # 右侧下矩形（与id3间距0.02，无重叠）
        {"id": 6, "shape": "circle", "radius": 0.008, "power": 10000, "center": (0.08, 0.035)},
        # 右边缘圆形（与id3/id4间距0.012）

        # 中心区域（填充空白）
        {"id": 1, "shape": "capsule", "length": 0.03, "width": 0.01, "rotation": 0, "power": 7000,
         "center": (0.05, 0.065)},
        # 中上横向胶囊（与周围间距≥0.008）
        {"id": 7, "shape": "capsule", "length": 0.025, "width": 0.01, "rotation": 0, "power": 8000,
         "center": (0.05, 0.01)},
        # 中下横向胶囊（与id5间距0.005）
        {"id": 8, "shape": "rect", "width": 0.015, "height": 0.01, "power": 7000, "center": (0.045, 0.035)}
        # 中心小矩形（与四周间距≥0.006）
    ]
    # 5. 生成热源矩阵并调用 plot_heat_source 可视化
    source_matrix = temp_solver.generate_source_matrix(heat_sources)
    # # 调用你的热源可视化函数
    # plot_heat_source(
    #     source_matrix=source_matrix,
    #     layout_domain=layout_domain,
    #     cooling_lines=cooling_lines,  # 传入散热线段用于绘图
    #     save_path="two.png"   # 保存路径（None则直接显示）
    # )
    plot_layout(
        components=heat_sources,
        layout_domain=layout_domain,
        mesh_size=mesh_size,
        save_path="layout_new.png"
    )
    # 6. 求解温度场并调用 plot_temperature_field 可视化
    u_sol, V = temp_solver.solve()  # 已在初始化时传入u0，无需重复传入
    # 提取坐标和温度值，插值为256x256矩阵（与你的生成逻辑一致）
    dof_coords = V.tabulate_dof_coordinates()
    x = dof_coords[:, 0]
    y = dof_coords[:, 1]
    solution_values = u_sol.x.array
    # 生成256x256网格
    x_step = layout_domain[0] / mesh_size[1]
    y_step = layout_domain[1] / mesh_size[0]
    x_256 = np.linspace(x_step/2, layout_domain[0]-x_step/2, mesh_size[1])
    y_256 = np.linspace(y_step/2, layout_domain[1]-y_step/2, mesh_size[0])
    X_256, Y_256 = np.meshgrid(x_256, y_256, indexing='xy')
    # 插值得到温度矩阵
    temp_matrix = griddata(
        (x, y), solution_values, (X_256, Y_256), method='cubic'
    )
    temp_matrix[np.isnan(temp_matrix)] = u0  # 填充异常值
    # 定义坐标范围
    x_range = (np.min(x), np.max(x))
    y_range = (np.min(y), np.max(y))
    # 可视化函数
    plot_temperature_field(
        temp_matrix=temp_matrix,
        x_range=x_range,
        y_range=y_range,
        save_path="temperature_new2.png"  # 保存路径（None则直接显示）
    )

    print("温度场和热源可视化完成！")
