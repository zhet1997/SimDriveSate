"""温度场求解器（支持外部控制u0、tolerance和导热系数kappa）"""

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

from fenicsx_solver_new import run_solver  # 导入支持kappa的run_solver
from utils import plot_temperature_field, plot_heat_source, plot_layout

class TemperatureFieldSolver:
    """温度场求解器（新增导热系数kappa控制）"""
    def __init__(self,
                 layout_domain: Tuple[float, float],  # 布局域尺寸 (width, height)
                 mesh_size: Tuple[int, int],         # 网格尺寸 (N×M)
                 u0: float = 298.0,                  # 边界温度
                 tolerance: float = 1e-8,            # 数值容差
                 kappa: float = 1.0                  # 新增：导热系数（单位：W/(m·K)），默认1.0
                 ):
        # 布局域和网格参数（原有逻辑保留）
        self.layout_width, self.layout_height = layout_domain
        self.mesh_N, self.mesh_M = mesh_size
        self.grid_width = self.layout_width / self.mesh_M
        self.grid_height = self.layout_height / self.mesh_N
        self.total_nodes = (self.mesh_N + 1, self.mesh_M + 1)

        # 核心参数（新增kappa的实例变量）
        self.u0 = u0  # 边界温度
        self.tolerance = tolerance  # 数值计算容差
        self.kappa = kappa  # 导热系数（用户可外部控制）

        # 存储计算结果（原有逻辑保留）
        self.source_matrix = None
        self.temperature_field = None
        self.function_space = None
        self.boundary_conditions = []

    def set_boundary_conditions(self, bcs: List[Tuple[Tuple[float, float], Tuple[float, float]]]):
        self.boundary_conditions = bcs
        return self

    def generate_source_matrix(self, heat_sources: List[Dict]) -> np.ndarray:
        """生成热源矩阵（原有逻辑完全保留）"""
        F = np.zeros(self.total_nodes, dtype=np.float64)  # 形状: (ny+1, nx+1)
        x_coords = np.linspace(0, self.layout_width, self.mesh_M + 1)
        y_coords = np.linspace(0, self.layout_height, self.mesh_N + 1)
        X, Y = np.meshgrid(x_coords, y_coords, indexing='xy')

        for source in heat_sources:
            shape = source["shape"]
            cx, cy = source["center"]
            power = source["power"]
            tol = self.tolerance

            if shape == "rect":
                w, h = source["width"], source["height"]
                mask = (X >= cx - w / 2 + tol) & (X <= cx + w / 2 - tol) & \
                       (Y >= cy - h / 2 + tol) & (Y <= cy + h / 2 - tol)

            elif shape == "circle":
                r = source["radius"]
                mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2 + tol

            elif shape == "capsule":
                length, width = source["length"], source["width"]
                rotation = source.get("rotation", 0)
                radius = width / 2
                rect_len = length - width

                if rotation == 0:
                    rect_mask = (X >= cx - rect_len / 2 + tol) & (X <= cx + rect_len / 2 - tol) & \
                                (Y >= cy - radius + tol) & (Y <= cy + radius - tol)
                    left_mask = (X <= cx - rect_len / 2 + tol) & \
                                ((X - (cx - rect_len / 2)) ** 2 + (Y - cy) ** 2 <= radius ** 2 + tol)
                    right_mask = (X >= cx + rect_len / 2 - tol) & \
                                 ((X - (cx + rect_len / 2)) ** 2 + (Y - cy) ** 2 <= radius ** 2 + tol)
                    mask = rect_mask | left_mask | right_mask

                elif rotation == 90:
                    rect_mask = (X >= cx - radius + tol) & (X <= cx + radius - tol) & \
                                (Y >= cy - rect_len / 2 + tol) & (Y <= cy + rect_len / 2 - tol)
                    bottom_mask = (Y <= cy - rect_len / 2 + tol) & \
                                  ((X - cx) ** 2 + (Y - (cy - rect_len / 2)) ** 2 <= radius ** 2 + tol)
                    top_mask = (Y >= cy + rect_len / 2 - tol) & \
                               ((X - cx) ** 2 + (Y - (cy + rect_len / 2)) ** 2 <= radius ** 2 + tol)
                    mask = rect_mask | bottom_mask | top_mask

                else:
                    raise ValueError(f"不支持的旋转角度: {rotation}，仅支持0和90度")

            else:
                raise ValueError(f"不支持的形状: {shape}")

            F[mask] = power
        self.source_matrix = F
        return F

    def solve(self) -> Tuple[np.ndarray, object]:
        """求解温度场（核心修改：传入导热系数kappa）"""
        if self.source_matrix is None:
            raise RuntimeError("请先调用generate_source_matrix生成热源矩阵")

        # 调用run_solver时，新增传递kappa=self.kappa
        u_sol, V = run_solver(
            ndim=2,
            length_x=self.layout_width,
            length_y=self.layout_height,
            bcs=self.boundary_conditions,
            u0=self.u0,
            nx=self.mesh_M,
            ny=self.mesh_N,
            F=self.source_matrix,
            kappa=self.kappa  # 关键：将类中定义的kappa传入求解器
        )

        self.temperature_field = u_sol
        self.function_space = V
        return u_sol, V

if __name__ == "__main__":
    # 1. 定义布局参数（新增导热系数示例：如铜的导热系数约401 W/(m·K)）
    layout_domain = (0.1, 0.08)  # (width, height) = (x方向长度, y方向长度)
    mesh_size = (256, 256)      # (N, M) = (y方向网格数, x方向网格数)
    u0 = 305                     # 边界温度（散热口温度）
    kappa = 401.0                # 显式设置导热系数（用户可根据材料修改）

    # 2. 创建温度场求解器实例（传入kappa参数）
    temp_solver = TemperatureFieldSolver(
        layout_domain=layout_domain,
        mesh_size=mesh_size,
        u0=u0,
        kappa=kappa  # 关键：将自定义的导热系数传入求解器
    )

    # 3. 设置边界条件（散热线段）
    cooling_lines = [
        {"endpoints": [(0.03, 0.0), (0.04, 0.0)]},  # 底部边界线段
    ]
    bcs = [line["endpoints"] for line in cooling_lines]
    temp_solver.set_boundary_conditions(bcs)

    # 4. 定义热源（原有逻辑保留）
    heat_sources = [
        # 左侧区域（纵向分布）
        {"id": 0, "shape": "capsule", "length": 0.04, "width": 0.01, "rotation": 90, "power": 4000,
         "center": (0.03, 0.04)},
        {"id": 2, "shape": "capsule", "length": 0.035, "width": 0.01, "rotation": 90, "power": 7000,
         "center": (0.015, 0.04)},
        {"id": 5, "shape": "circle", "radius": 0.007, "power": 5000, "center": (0.024, 0.01)},

        # 右侧区域（横向分布）
        {"id": 3, "shape": "rect", "width": 0.02, "height": 0.01, "power": 8000, "center": (0.07, 0.05)},
        {"id": 4, "shape": "rect", "width": 0.01, "height": 0.02, "power": 5000, "center": (0.07, 0.015)},
        {"id": 6, "shape": "circle", "radius": 0.008, "power": 10000, "center": (0.08, 0.035)},

        # 中心区域（填充空白）
        {"id": 1, "shape": "capsule", "length": 0.03, "width": 0.01, "rotation": 0, "power": 7000,
         "center": (0.05, 0.065)},
        {"id": 7, "shape": "capsule", "length": 0.025, "width": 0.01, "rotation": 0, "power": 8000,
         "center": (0.05, 0.01)},
        {"id": 8, "shape": "rect", "width": 0.015, "height": 0.01, "power": 7000, "center": (0.045, 0.035)}
    ]

    # 5. 生成热源矩阵并可视化
    source_matrix = temp_solver.generate_source_matrix(heat_sources)
    plot_layout(
        components=heat_sources,
        layout_domain=layout_domain,
        mesh_size=mesh_size,
        save_path="layout_new.png"
    )

    # 6. 求解温度场（此时会使用传入的kappa=401.0）
    u_sol, V = temp_solver.solve()

    # 7. 温度场插值与可视化（原有逻辑保留）
    dof_coords = V.tabulate_dof_coordinates()
    x = dof_coords[:, 0]
    y = dof_coords[:, 1]
    solution_values = u_sol.x.array

    x_step = layout_domain[0] / mesh_size[1]
    y_step = layout_domain[1] / mesh_size[0]
    x_256 = np.linspace(x_step/2, layout_domain[0]-x_step/2, mesh_size[1])
    y_256 = np.linspace(y_step/2, layout_domain[1]-y_step/2, mesh_size[0])
    X_256, Y_256 = np.meshgrid(x_256, y_256, indexing='xy')

    temp_matrix = griddata(
        (x, y), solution_values, (X_256, Y_256), method='cubic'
    )
    temp_matrix[np.isnan(temp_matrix)] = u0

    x_range = (np.min(x), np.max(x))
    y_range = (np.min(y), np.max(y))
    plot_temperature_field(
        temp_matrix=temp_matrix,
        x_range=x_range,
        y_range=y_range,
        save_path="temperature_new2.png"
    )

    print(f"温度场求解完成！使用的导热系数：{kappa} W/(m·K)")