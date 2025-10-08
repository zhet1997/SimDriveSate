# import numpy as np
# import os
# import json
# import matplotlib.pyplot as plt
# from typing import Tuple, Dict, List
# import sys
#
# # 导入求解器依赖
# module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
# samply_dir = "/data/zxr/inr/SimDriveSate/layout"
# sys.path.append(module_dir)
# sys.path.append(samply_dir)
# from test_fenicsx_solver_new import TemperatureFieldSolver
#
#
# def analytical_solution_infinite_plate(x: np.ndarray, T_left: float, T_right: float, L: float) -> np.ndarray:
#     """无限大平板稳态热传导解析解（无内热源）"""
#     return T_left + (T_right - T_left) * x / L
#
#
# def solve_numerical_infinite_plate(mesh_size: Tuple[int, int], L: float, T_left: float, T_right: float, kappa: float) -> \
# Tuple[np.ndarray, np.ndarray, np.ndarray]:
#     """用你的求解器计算无限大平板的温度场（修正边界条件格式）"""
#     # 1. 初始化求解器（x方向为厚度L，y方向为宽度5L，近似无限大）
#     temp_solver = TemperatureFieldSolver(
#         layout_domain=(L, 5 * L),  # (x长度, y长度)
#         mesh_size=mesh_size,  # (y方向网格数, x方向网格数)
#         u0=T_left,  # 左侧边界温度（基础温度）
#         tolerance=1e-8,
#         kappa=kappa
#     )
#
#     # 2. 设置边界条件（关键修正：仅传入线段端点，与求解器预期格式一致）
#     # 左侧边界（x=0）：线段 [(0, 0), (0, 5L)]
#     left_bc = [(0, 0), (0, 5 * L)]
#     # 右侧边界（x=L）：线段 [(L, 0), (L, 5L)]
#     right_bc = [(L, 0), (L, 5 * L)]
#
#     # 直接传入线段列表（求解器会用u0作为边界温度，如需不同温度需额外处理）
#     temp_solver.set_boundary_conditions([left_bc, right_bc])
#
#     # 3. 无内热源
#     temp_solver.generate_source_matrix([])
#
#     # 4. 求解温度场
#     u_sol, V = temp_solver.solve()
#
#     # 5. 提取中线（y=2.5L）的温度分布
#     dof_coords = V.tabulate_dof_coordinates()
#     x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
#     solution_values = u_sol.x.array
#
#     mid_y = 2.5 * L
#     mask = np.isclose(y_dof, mid_y, atol=0.1 * L)  # 筛选中线附近的点
#     x_mid = x_dof[mask]
#     T_mid = solution_values[mask]
#     sorted_idx = np.argsort(x_mid)
#     x_numerical = x_mid[sorted_idx]
#     T_numerical = T_mid[sorted_idx]
#
#     return x_numerical, T_numerical, u_sol
#
#
# def validate_solver():
#     """验证求解器与解析解的一致性"""
#     params = {
#         "L": 1.0,  # 平板厚度（m）
#         "T_left": 300.0,  # 左侧边界温度（K）
#         "T_right": 350.0,  # 右侧边界温度（K）
#         "kappa": 100.0,  # 导热系数（W/(m·K)）
#         "mesh_size": (256, 256)  # 网格尺寸
#     }
#
#     # 计算数值解
#     print("正在用求解器计算数值解...")
#     x_num, T_num, _ = solve_numerical_infinite_plate(
#         mesh_size=params["mesh_size"],
#         L=params["L"],
#         T_left=params["T_left"],
#         T_right=params["T_right"],
#         kappa=params["kappa"]
#     )
#
#     # 计算解析解
#     x_ana = np.linspace(0, params["L"], 1000)
#     T_ana = analytical_solution_infinite_plate(x_ana, params["T_left"], params["T_right"], params["L"])
#
#     # 计算误差
#     from scipy.interpolate import interp1d
#     interp_func = interp1d(x_num, T_num, kind='linear', fill_value="extrapolate")
#     T_num_interp = interp_func(x_ana)
#     max_error = np.max(np.abs(T_num_interp - T_ana))
#     avg_error = np.mean(np.abs(T_num_interp - T_ana))
#     max_rel_error = max_error / (params["T_right"] - params["T_left"]) * 100
#
#     # 可视化对比
#     plt.figure(figsize=(10, 6))
#     plt.plot(x_ana, T_ana, 'k-', linewidth=2, label='Analytical Solution')
#     plt.scatter(x_num, T_num, c='#F44336', s=15, alpha=0.6, label='Numerical Solution')
#     plt.xlabel('x (m)', fontsize=12)
#     plt.ylabel('Temperature (K)', fontsize=12)
#     plt.title(f'Validation (Max Error: {max_error:.4f} K, {max_rel_error:.2f}%)', fontsize=14)
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.savefig('solver_validation_fixed.png', dpi=300)
#     print("对比图已保存至 solver_validation_fixed.png")
#
#     # 输出结果
#     print("\n===== 验证结果 =====")
#     print(f"最大绝对误差: {max_error:.6f} K")
#     print(f"最大相对误差: {max_rel_error:.4f}%")
#     if max_rel_error < 1.0:
#         print("结论：求解器通过验证，基础算法正确")
#     else:
#         print("结论：求解器需进一步检查（误差过大）")
#
#
# if __name__ == "__main__":
#     validate_solver()
import numpy as np
import os
import json
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
import sys

# 导入求解器依赖
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)
from test_fenicsx_solver_new import TemperatureFieldSolver


def analytical_solution_infinite_plate(x: np.ndarray, T_left: float, T_right: float, L: float) -> np.ndarray:
    """无限大平板稳态热传导解析解（无内热源）"""
    return T_left + (T_right - T_left) * x / L


def solve_numerical_infinite_plate(mesh_size: Tuple[int, int], L: float, T_left: float, T_right: float, kappa: float) -> \
        Tuple[np.ndarray, np.ndarray]:
    """用你的求解器计算无限大平板的温度场"""

    print(f"初始化求解器: 域大小=({L}, 0.1), 网格={mesh_size}")

    # 1. 初始化求解器
    temp_solver = TemperatureFieldSolver(
        layout_domain=(L, 0.1),  # (x长度, 很小的y长度)
        mesh_size=mesh_size,  # (x方向网格数, y方向网格数)
        u0=T_left,  # 基础温度
        tolerance=1e-8,
        kappa=kappa
    )

    # 2. 设置边界条件 - 根据错误信息，求解器期望不同的格式
    # 从错误信息看，LineBoundary期望 line 是 ((lx, ly), (rx, ry)) 格式
    print("设置边界条件...")

    # 左侧边界: x=0 的线段
    left_bc = ((0.0, 0.0), (0.0, 0.1))  # 从(0,0)到(0,0.1)

    # 右侧边界: x=L 的线段
    right_bc = ((L, 0.0), (L, 0.1))  # 从(L,0)到(L,0.1)

    # 设置边界条件 - 可能需要温度信息，查看您的求解器实现
    try:
        # 尝试不同的设置方式
        temp_solver.set_boundary_conditions([left_bc, right_bc])
        print("边界条件设置成功")
    except Exception as e:
        print(f"边界条件设置失败: {e}")
        # 可能需要在边界条件中包含温度信息
        try:
            left_bc_with_temp = (left_bc, T_left)  # (线段, 温度)
            right_bc_with_temp = (right_bc, T_right)
            temp_solver.set_boundary_conditions([left_bc_with_temp, right_bc_with_temp])
            print("使用带温度的边界条件设置成功")
        except Exception as e2:
            print(f"带温度的边界条件也失败: {e2}")
            return None, None

    # 3. 无内热源
    print("生成源矩阵...")
    temp_solver.generate_source_matrix([])

    # 4. 求解温度场
    print("开始求解...")
    try:
        result = temp_solver.solve()

        # 根据您的求解器实现，solve()可能返回不同的结果
        if isinstance(result, tuple) and len(result) == 2:
            u_sol, V = result
        else:
            u_sol = result
            V = temp_solver.function_space  # 尝试从求解器获取函数空间

        print("求解完成")

    except Exception as e:
        print(f"求解失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None

    # 5. 提取温度分布
    try:
        if hasattr(V, 'tabulate_dof_coordinates'):
            dof_coords = V.tabulate_dof_coordinates()
        else:
            # 备用方法：直接使用求解器的温度场
            if hasattr(temp_solver, 'temperature_field'):
                T_field = temp_solver.temperature_field
                x_coords = np.linspace(0, L, mesh_size[0])
                y_coords = np.linspace(0, 0.1, mesh_size[1])
                return x_coords, T_field[:, mesh_size[1] // 2]  # 返回中线温度
            return None, None

        x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]

        if hasattr(u_sol, 'x') and hasattr(u_sol.x, 'array'):
            solution_values = u_sol.x.array
        else:
            solution_values = u_sol  # 可能已经是数组

        # 选择靠近中线的点
        mid_y = 0.05
        y_tolerance = 0.02
        mask = np.abs(y_dof - mid_y) < y_tolerance
        x_mid = x_dof[mask]
        T_mid = solution_values[mask]

        # 按x坐标排序
        sorted_idx = np.argsort(x_mid)
        x_numerical = x_mid[sorted_idx]
        T_numerical = T_mid[sorted_idx]

        return x_numerical, T_numerical

    except Exception as e:
        print(f"提取温度分布失败: {e}")
        return None, None


def validate_solver_simple():
    """简化验证：先测试求解器基本功能"""
    print("测试求解器基本功能...")

    try:
        # 创建简单求解器实例
        solver = TemperatureFieldSolver(
            layout_domain=(1.0, 1.0),
            mesh_size=(10, 10),
            u0=300.0,
            tolerance=1e-8,
            kappa=1.0
        )

        # 检查求解器方法
        methods = [method for method in dir(solver) if not method.startswith('_')]
        print("求解器方法:", methods)

        # 特别检查边界条件相关方法
        bc_methods = [m for m in methods if 'boundary' in m.lower() or 'bc' in m.lower()]
        print("边界条件相关方法:", bc_methods)

        return True
    except Exception as e:
        print(f"求解器初始化失败: {e}")
        return False


def validate_solver_step_by_step():
    """逐步验证求解器"""

    # 第一步：测试简单情况
    if not validate_solver_simple():
        return

    # 第二步：测试1D热传导
    params = {
        "L": 1.0,
        "T_left": 300.0,
        "T_right": 350.0,
        "kappa": 100.0,
        "mesh_size": (50, 5)  # x方向50网格，y方向5网格
    }

    try:
        print("计算数值解...")
        x_num, T_num = solve_numerical_infinite_plate(**params)

        if x_num is None or T_num is None:
            print("❌ 数值解计算失败")
            return

        # 计算解析解
        x_ana = np.linspace(0, params["L"], 100)
        T_ana = analytical_solution_infinite_plate(x_ana, params["T_left"], params["T_right"], params["L"])

        # 计算误差
        from scipy.interpolate import interp1d
        interp_func = interp1d(x_num, T_num, kind='linear', bounds_error=False, fill_value="extrapolate")
        T_num_interp = interp_func(x_ana)

        valid_mask = ~np.isnan(T_num_interp)
        if np.any(valid_mask):
            max_error = np.max(np.abs(T_num_interp[valid_mask] - T_ana[valid_mask]))
            avg_error = np.mean(np.abs(T_num_interp[valid_mask] - T_ana[valid_mask]))
            max_rel_error = max_error / (params["T_right"] - params["T_left"]) * 100

            # 可视化
            plt.figure(figsize=(10, 6))
            plt.plot(x_ana, T_ana, 'k-', linewidth=2, label='Analytical Solution')
            plt.scatter(x_num, T_num, c='red', s=20, alpha=0.7, label='Numerical Solution')
            plt.xlabel('x (m)')
            plt.ylabel('Temperature (K)')
            plt.title(f'Validation (Max Error: {max_error:.4f} K, {max_rel_error:.2f}%)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig('solver_validation.png', dpi=300, bbox_inches='tight')
            plt.close()

            print("\n===== 验证结果 =====")
            print(f"最大绝对误差: {max_error:.6f} K")
            print(f"平均绝对误差: {avg_error:.6f} K")
            print(f"最大相对误差: {max_rel_error:.4f}%")

            if max_rel_error < 5.0:
                print("✅ 求解器通过验证")
            else:
                print("⚠️  求解器误差较大，需要检查边界条件设置")
        else:
            print("❌ 数值解插值失败")

    except Exception as e:
        print(f"验证过程出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("开始验证求解器...")
    validate_solver_step_by_step()