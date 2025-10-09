import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
from scipy.interpolate import griddata
from matplotlib.patches import Rectangle, Circle
import sys

# 完整的实现代码
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)

# 导入温度场求解器
from test_fenicsx_solver_new import TemperatureFieldSolver

# -------------------------- 全局可视化配置 --------------------------
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 100
plt.rcParams["font.size"] = 10


# -------------------------- 1. 正交基与量纲缩放核心逻辑 --------------------------
def define_dimensional_constraints():
    """定义量纲约束：导热率κ必须不变（量纲向量 [M, L, t, T]）"""
    kappa_dim = np.array([1, 2, -3, -1])  # [M指数, L指数, t指数, T指数]
    return kappa_dim


def find_orthogonal_basis(kappa_dim: np.ndarray) -> List[np.ndarray]:
    """计算量纲零空间的正交基（3个自由度）"""
    A = kappa_dim.reshape(1, -1)
    _, _, Vh = np.linalg.svd(A)
    null_space = Vh[1:].T

    alpha1, alpha2, alpha3 = null_space[:, 0], null_space[:, 1], null_space[:, 2]

    # 验证正交性
    assert np.isclose(np.dot(alpha1, kappa_dim), 0), f"基1不满足κ约束：点积={np.dot(alpha1, kappa_dim):.6f}"
    assert np.isclose(np.dot(alpha2, kappa_dim), 0), f"基2不满足κ约束：点积={np.dot(alpha2, kappa_dim):.6f}"
    assert np.isclose(np.dot(alpha3, kappa_dim), 0), f"基3不满足κ约束：点积={np.dot(alpha3, kappa_dim):.6f}"

    # 正交化+归一化
    alpha2 = alpha2 - (np.dot(alpha2, alpha1) / np.dot(alpha1, alpha1)) * alpha1
    alpha3 = alpha3 - (np.dot(alpha3, alpha1) / np.dot(alpha1, alpha1)) * alpha1 - \
             (np.dot(alpha3, alpha2) / np.dot(alpha2, alpha2)) * alpha2
    alpha1, alpha2, alpha3 = [vec / np.linalg.norm(vec) for vec in [alpha1, alpha2, alpha3]]

    # 打印基向量（控制台）
    print("✅ 正交基生成完成（含时间维度，确保κ不变）：")
    dim_labels = ["α_M（质量）", "α_L（长度）", "α_t（时间）", "α_T（温度）"]
    for vec, name in zip([alpha1, alpha2, alpha3], ["基1", "基2", "基3"]):
        rounded = [float(x) for x in vec.round(4)]
        print(f"{name}: {rounded} → {dict(zip(dim_labels, rounded))}")
    return [alpha1, alpha2, alpha3]


def calculate_alpha_vector(basis: List[np.ndarray], coefficients: List[float]) -> np.ndarray:
    """选定系数→生成完整α向量（含时间维度）"""
    alpha = coefficients[0] * basis[0] + coefficients[1] * basis[1] + coefficients[2] * basis[2]

    # 打印α向量
    dim_labels = ["α_M（质量）", "α_L（长度）", "α_t（时间）", "α_T（温度）"]
    alpha_rounded = [float(x) for x in alpha.round(4)]
    print(f"\n✅ 选定系数对应的α向量：{alpha_rounded}")
    for key, val in zip(dim_labels, alpha_rounded):
        print(f"   - {key}: {val}")
    return alpha


def calculate_scaling_factors(alpha: np.ndarray) -> Dict[str, float]:
    """α向量→完整缩放系数（含量纲公式）"""
    # 基础物理量缩放
    mass_scale = np.exp(alpha[0])  # exp(α_M)
    length_scale = np.exp(alpha[1])  # exp(α_L)
    time_scale = np.exp(alpha[2])  # exp(α_t)
    temp_scale = np.exp(alpha[3])  # exp(α_T)

    # 派生物理量缩放
    area_scale = length_scale ** 2  # exp(2α_L)
    power_scale = (mass_scale * length_scale ** 2) / (time_scale ** 3)  # exp(α_M + 2α_L - 3α_t)
    power_density_scale = power_scale / area_scale  # exp(α_M - 3α_t)
    kappa_scale = (mass_scale * length_scale ** 2) / (time_scale ** 3 * temp_scale)  # 应为1

    scales = {
        "mass": mass_scale,
        "length": length_scale,
        "time": time_scale,
        "temperature": temp_scale,
        "area": area_scale,
        "power": power_scale,  # 总功率缩放系数
        "power_density": power_density_scale,  # 功率密度缩放系数
        "thermal_conductivity": kappa_scale
    }

    # 验证约束
    assert np.isclose(scales["thermal_conductivity"], 1.0, atol=1e-6), \
        f"❌ 导热率约束失效：缩放系数={scales['thermal_conductivity']:.6f}"

    # 打印缩放系数
    print(f"\n✅ 完整缩放系数：")
    print(f"   - 质量：{mass_scale:.4f}（exp(α_M)）")
    print(f"   - 长度：{length_scale:.4f}（exp(α_L)）")
    print(f"   - 时间：{time_scale:.4f}（exp(α_t)）")
    print(f"   - 温度：{temp_scale:.4f}（exp(α_T)）")
    print(f"   - 面积：{area_scale:.4f}（长度²）")
    print(f"   - 总功率：{power_scale:.4f}（质量·长度²/时间³）")
    print(f"   - 功率密度：{power_density_scale:.4f}（功率/面积）")
    print(f"   - 导热率：{kappa_scale:.6f}（约束，应为1）")
    return scales


# -------------------------- 2. 数据映射（处理所有字段） --------------------------
def load_original_data(input_dir: str) -> Tuple[Dict, np.ndarray, np.ndarray, Tuple[float, float]]:
    """加载原始数据：Config+温度场+热源矩阵"""
    json_path = os.path.join(input_dir, "sample_info.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"原始Config不存在：{json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        original_config = json.load(f)

    # 验证关键字段
    required_fields = ["components", "layout_domain", "boundary_temperature", "material_kappa", "cooling_lines"]
    for field in required_fields:
        if field not in original_config:
            raise KeyError(f"原始Config缺少字段：{field}")
    for i, comp in enumerate(original_config["components"]):
        for field in ["power", "total_power", "area"]:
            if field not in comp:
                raise KeyError(f"元件{i}缺少'{field}'字段")

    temp_path = os.path.join(input_dir, "temperature.npy")
    if not os.path.exists(temp_path):
        raise FileNotFoundError(f"原始温度场不存在：{temp_path}")
    original_temp = np.load(temp_path)
    original_temp = np.squeeze(original_temp)
    if len(original_temp.shape) != 2:
        raise ValueError(f"温度场必须是2维，当前形状：{original_temp.shape}")

    heat_path = os.path.join(input_dir, "heat_source.npy")
    if not os.path.exists(heat_path):
        raise FileNotFoundError(f"原始热源矩阵不存在：{heat_path}")
    original_heat = np.load(heat_path)
    original_heat = np.squeeze(original_heat)

    # 处理layout_domain
    original_domain = tuple(original_config["layout_domain"])
    if len(original_domain) != 2:
        raise ValueError(f"layout_domain必须包含2个元素，当前有{len(original_domain)}个")

    print(
        f"\n✅ 原始数据加载完成：布局域{original_domain}，温度场形状{original_temp.shape}，热源矩阵形状{original_heat.shape}")
    return original_config, original_temp, original_heat, original_domain


def map_to_scaled_config(original_config: Dict, scales: Dict[str, float]) -> Dict:
    """原始Config→缩放后Config（处理所有需要映射的字段）"""
    scaled_config = original_config.copy()
    L = scales["length"]  # 长度缩放系数
    T = scales["temperature"]  # 温度缩放系数
    P_total = scales["power"]  # 总功率缩放系数
    P_density = scales["power_density"]  # 功率密度缩放系数
    A_scale = scales["area"]  # 面积缩放系数

    # 1. 缩放布局域
    scaled_config["layout_domain"] = [x * L for x in original_config["layout_domain"]]

    # 2. 缩放边界温度
    scaled_config["boundary_temperature"] = original_config["boundary_temperature"] * T

    # 3. 导热率保持不变（约束）
    scaled_config["material_kappa"] = original_config["material_kappa"] * scales["thermal_conductivity"]

    # 4. 缩放元件
    scaled_config["components"] = []
    for comp in original_config["components"]:
        scaled_comp = comp.copy()
        # 缩放几何参数
        for key in ["width", "height", "radius", "length"]:
            if key in scaled_comp:
                scaled_comp[key] = comp[key] * L
        # 缩放中心坐标
        scaled_comp["center"] = [x * L for x in comp["center"]]
        # 缩放面积
        scaled_comp["area"] = comp["area"] * A_scale
        # 缩放功率密度
        scaled_comp["power"] = comp["power"] * P_density
        # 缩放总功率
        scaled_comp["total_power"] = comp["total_power"] * P_total
        scaled_config["components"].append(scaled_comp)

    # 5. 缩放冷却线
    scaled_config["cooling_lines"] = []
    for line in original_config["cooling_lines"]:
        scaled_line = line.copy()
        scaled_line["length"] = line["length"] * L
        scaled_line["endpoints"] = [[x * L for x in pt] for pt in line["endpoints"]]
        scaled_config["cooling_lines"].append(scaled_line)

    # 6. 保持单位说明
    if "units" in original_config:
        scaled_config["units"] = original_config["units"]

    return scaled_config


def map_to_scaled_temperature(original_temp: np.ndarray, temp_scale: float) -> np.ndarray:
    """原始温度场→理论缩放后温度场"""
    scaled_temp = original_temp * temp_scale
    print(f"\n✅ 理论温度场映射完成：")
    print(f"   - 原始范围：[{original_temp.min():.1f}, {original_temp.max():.1f}] K")
    print(f"   - 理论缩放后范围：[{scaled_temp.min():.1f}, {scaled_temp.max():.1f}] K")
    return scaled_temp


def map_to_scaled_heat_source(original_heat: np.ndarray, power_density_scale: float) -> np.ndarray:
    """原始热源矩阵→理论缩放后热源矩阵"""
    scaled_heat = original_heat * power_density_scale
    print(f"\n✅ 理论热源矩阵映射完成：")
    print(f"   - 原始范围：[{original_heat.min():.1f}, {original_heat.max():.1f}] W/m²")
    print(f"   - 理论缩放后范围：[{scaled_heat.min():.1f}, {scaled_heat.max():.1f}] W/m²")
    return scaled_heat


# -------------------------- 3. 温度场求解（调用求解器） --------------------------
def solve_scaled_temperature_field(
        scaled_json_path: str,
        mesh_size: Tuple[int, int] = (256, 256)
) -> Tuple[np.ndarray, np.ndarray]:
    """调用求解器，计算缩放后配置的“真实”温度场和热源矩阵"""
    # 加载缩放配置
    with open(scaled_json_path, 'r', encoding='utf-8') as f:
        scaled_config = json.load(f)

    # 提取核心参数
    layout_domain = tuple(scaled_config["layout_domain"])
    boundary_temp = scaled_config["boundary_temperature"]
    material_kappa = scaled_config["material_kappa"]
    components = scaled_config["components"]
    cooling_lines = scaled_config["cooling_lines"]

    # 初始化求解器
    solver = TemperatureFieldSolver(
        layout_domain=layout_domain,
        mesh_size=mesh_size,
        u0=boundary_temp,
        tolerance=1e-8,
        kappa=material_kappa
    )

    # 设置边界条件
    boundary_endpoints = [line["endpoints"] for line in cooling_lines]
    solver.set_boundary_conditions(boundary_endpoints)

    # 生成热源矩阵
    heat_sources = []
    for comp in components:
        src = {
            "shape": comp["shape"],
            "center": comp["center"],
            "power": comp["power"],
            "total_power": comp["total_power"]
        }
        if comp["shape"] == "rect":
            src["width"], src["height"] = comp["width"], comp["height"]
        elif comp["shape"] == "circle":
            src["radius"] = comp["radius"]
        elif comp["shape"] == "capsule":
            src["length"], src["width"] = comp["length"], comp["width"]
            src["rotation"] = comp.get("rotation", 0)
        heat_sources.append(src)

    source_matrix = solver.generate_source_matrix(heat_sources)

    # 求解温度场
    u_solution, function_space = solver.solve()

    # 插值到规则网格
    dof_coords = function_space.tabulate_dof_coordinates()
    x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
    solution_values = u_solution.x.array

    mesh_N, mesh_M = mesh_size
    domain_width, domain_height = layout_domain
    x_step, y_step = domain_width / mesh_M, domain_height / mesh_N
    x_grid = np.linspace(x_step / 2, domain_width - x_step / 2, mesh_M)
    y_grid = np.linspace(y_step / 2, domain_height - y_step / 2, mesh_N)
    X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')

    temp_grid = griddata(
        points=(x_dof, y_dof),
        values=solution_values,
        xi=(X_grid, Y_grid),
        method='cubic'
    )
    temp_grid[np.isnan(temp_grid)] = boundary_temp

    print(f"\n✅ 真实温度场求解完成：范围[{temp_grid.min():.1f}, {temp_grid.max():.1f}] K")
    return temp_grid, source_matrix


# -------------------------- 4. 可视化函数（对比图专用） --------------------------
def plot_layout_comparison(
        original_components: List[Dict],
        scaled_components: List[Dict],
        original_domain: Tuple[float, float],
        scaled_domain: Tuple[float, float],
        mesh_size: Tuple[int, int],
        save_path: str
):
    """绘制原始与缩放后理论的布局对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Component Layout Comparison", fontsize=14, fontweight="bold")

    # 原始布局
    plot_layout_single(original_components, original_domain, mesh_size, "Original Layout", ax1)
    ax1.set_title(f"Original Layout (Domain: {original_domain[0]:.2f}×{original_domain[1]:.2f}m)")

    # 缩放后理论布局
    plot_layout_single(scaled_components, scaled_domain, mesh_size, "Scaled Layout", ax2)
    ax2.set_title(f"Scaled Layout (Domain: {scaled_domain[0]:.2f}×{scaled_domain[1]:.2f}m)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Layout comparison plot saved to: {save_path}")
    plt.close()


def plot_layout_single(components: List[Dict], domain: Tuple[float, float], mesh_size: Tuple[int, int], title: str,
                       ax: plt.Axes):
    """单个布局的绘制逻辑（显示 ID、功率、尺寸 + 区域尺寸标注）"""
    layout_width, layout_height = domain
    mesh_N, mesh_M = mesh_size

    shape_colors = {
        'rect': '#FF6B6B',  # 红色：矩形
        'circle': '#4ECDC4',  # 青色：圆形
        'capsule': '#45B7D1'  # 蓝色：胶囊
    }

    ax.set_xlim(0, layout_width)
    ax.set_ylim(0, layout_height)
    ax.set_aspect('equal')
    ax.set_xlabel("X Coordinate (m)")
    ax.set_ylabel("Y Coordinate (m)")
    ax.set_xticks([])
    ax.set_yticks([])

    for comp in components:
        cx, cy = comp["center"]
        shape = comp["shape"]
        color = shape_colors[shape]

        # 1. 绘制元件几何形状
        if shape == "rect":
            w, h = comp["width"], comp["height"]
            rect = Rectangle(
                (cx - w / 2, cy - h / 2), w, h,
                fill=True, facecolor=color, edgecolor='none', alpha=0.7)
            ax.add_patch(rect)
        elif shape == "circle":
            r = comp["radius"]
            circle = Circle(
                (cx, cy), r,
                fill=True, facecolor=color, edgecolor='none', alpha=0.7)
            ax.add_patch(circle)
        elif shape == "capsule":
            length = comp["length"]
            width = comp["width"]
            rotation = comp.get("rotation", 0)
            radius = width / 2
            rect_len = length - width

            if rotation == 0:
                rect = Rectangle(
                    (cx - rect_len / 2, cy - radius),
                    rect_len, width,
                    fill=True, facecolor=color, edgecolor='none', alpha=0.7)
                ax.add_patch(rect)
                ax.add_patch(Circle((cx - rect_len / 2, cy), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))
                ax.add_patch(Circle((cx + rect_len / 2, cy), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))
            elif rotation == 90:
                rect = Rectangle(
                    (cx - radius, cy - rect_len / 2),
                    width, rect_len,
                    fill=True, facecolor=color, edgecolor='none', alpha=0.7)
                ax.add_patch(rect)
                ax.add_patch(Circle((cx, cy - rect_len / 2), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))
                ax.add_patch(Circle((cx, cy + rect_len / 2), radius,
                                    fill=True, facecolor=color, edgecolor='none', alpha=0.7))

        # 2. 构建标注文本：ID + 缩放后功率 + 尺寸
        label_lines = [
            f"ID: {comp['id']}",
            f"P: {comp['total_power']:.1f}W"  # 已通过map_to_scaled_config缩放
        ]
        if shape == "rect":
            label_lines.append(f"S: {comp['width']:.2f}×{comp['height']:.2f}m")
        elif shape == "circle":
            label_lines.append(f"R: {comp['radius']:.2f}m")
        elif shape == "capsule":
            label_lines.append(f"S: {comp['length']:.2f}×{comp['width']:.2f}m")
        label_text = "\n".join(label_lines)

        ax.text(
            cx, cy,
            label_text,
            ha='center', va='center', fontsize=10, color='black', fontweight='bold'
        )


def plot_heat_source_comparison(
        original_heat: np.ndarray,
        scaled_theory_heat: np.ndarray,
        original_domain: Tuple[float, float],
        scaled_domain: Tuple[float, float],
        original_cooling: List[Dict],
        scaled_cooling: List[Dict],
        save_path: str
):
    """绘制原始与缩放后理论的热源矩阵对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Heat Source Matrix Comparison", fontsize=14, fontweight="bold")

    # 原始热源矩阵
    plot_heat_source_single(original_heat, (0, original_domain[0]), (0, original_domain[1]), original_cooling,
                            "Original Heat Source", ax1)
    ax1.set_title("Original Heat Source")

    # 缩放后理论热源矩阵
    plot_heat_source_single(scaled_theory_heat, (0, scaled_domain[0]), (0, scaled_domain[1]), scaled_cooling,
                            "Scaled Theory Heat Source", ax2)
    ax2.set_title("Scaled Theory Heat Source")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Heat source comparison plot saved to: {save_path}")
    plt.close()


def plot_heat_source_single(
        source_matrix: np.ndarray,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        cooling_lines: List[Dict],
        title: str,
        ax: plt.Axes
):
    """单个热源矩阵的绘制逻辑（辅助函数）"""
    im = ax.imshow(
        source_matrix,
        cmap='hot',
        aspect='equal',
        origin='lower',
        extent=[x_range[0], x_range[1], y_range[0], y_range[1]]
    )

    # 白色双线+端点标识
    for idx, line in enumerate(cooling_lines, 1):
        (x1, y1), (x2, y2) = line['endpoints']
        ax.plot([x1, x2], [y1, y2], 'k-', linewidth=4, alpha=0.8)
        ax.plot([x1, x2], [y1, y2], 'w-', linewidth=3, alpha=0.9)
        ax.plot(x1, y1, 'ko', markersize=8)
        ax.plot(x1, y1, 'wo', markersize=6)
        ax.plot(x2, y2, 'ko', markersize=8)
        ax.plot(x2, y2, 'wo', markersize=6)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Heat Flux (W/m²)')
    ax.set_xlabel('X Coordinate (m)')
    ax.set_ylabel('Y Coordinate (m)')
    ax.set_title(title)


# def plot_temperature_comparison(
#         original_temp: np.ndarray,
#         scaled_theory_temp: np.ndarray,
#         scaled_solved_temp: np.ndarray,
#         original_domain: Tuple[float, float],
#         scaled_domain: Tuple[float, float],
#         scales: Dict[str, float],
#         save_path: str
# ):
#     """对比：原始、理论缩放、真实求解温度场 + 残差（统一温度标度）"""
#     # 计算三个温度场的全局最小/最大值，作为统一标度范围
#     original_min, original_max = original_temp.min(), original_temp.max()
#     scaled_theory_min, scaled_theory_max = scaled_theory_temp.min(), scaled_theory_temp.max()
#     scaled_solved_min, scaled_solved_max = scaled_solved_temp.min(), scaled_solved_temp.max()
#     global_min = min(original_min, scaled_theory_min, scaled_solved_min)
#     global_max = max(original_max, scaled_theory_max, scaled_solved_max)
#
#     fig, axes = plt.subplots(2, 2, figsize=(16, 12))
#     fig.suptitle(
#         f"Temperature Field Comparison\nTime Scaling: {scales['time']:.4f} → Power Scaling: {scales['power']:.4f}",
#         fontsize=14, fontweight="bold", y=0.95
#     )
#
#     # 1. 原始温度场（统一标度）
#     ax0 = axes[0, 0]
#     im0 = ax0.imshow(
#         original_temp,
#         cmap='jet',
#         aspect='equal',
#         origin='lower',
#         extent=[0, original_domain[0], 0, original_domain[1]],
#         vmin=global_min,
#         vmax=global_max
#     )
#     ax0.set_title("Original Temperature Field")
#     ax0.set_xlabel("X Coordinate (m)")
#     ax0.set_ylabel("Y Coordinate (m)")
#     fig.colorbar(im0, ax=ax0, label='Temperature (K)')
#
#     # 2. 理论缩放温度场（统一标度）
#     ax1 = axes[0, 1]
#     im1 = ax1.imshow(
#         scaled_theory_temp,
#         cmap='jet',
#         aspect='equal',
#         origin='lower',
#         extent=[0, scaled_domain[0], 0, scaled_domain[1]],
#         vmin=global_min,
#         vmax=global_max
#     )
#     ax1.set_title(f"Theory Scaled (T-scale: {scales['temperature']:.4f})")
#     ax1.set_xlabel("X Coordinate (m)")
#     ax1.set_ylabel("Y Coordinate (m)")
#     fig.colorbar(im1, ax=ax1, label='Temperature (K)')
#
#     # 3. 真实求解温度场（统一标度）
#     ax2 = axes[1, 0]
#     im2 = ax2.imshow(
#         scaled_solved_temp,
#         cmap='jet',
#         aspect='equal',
#         origin='lower',
#         extent=[0, scaled_domain[0], 0, scaled_domain[1]],
#         vmin=global_min,
#         vmax=global_max
#     )
#     ax2.set_title("Solved Scaled Temperature Field")
#     ax2.set_xlabel("X Coordinate (m)")
#     ax2.set_ylabel("Y Coordinate (m)")
#     fig.colorbar(im2, ax=ax2, label='Temperature (K)')
#
#     # 4. 残差（对称范围）
#     ax3 = axes[1, 1]
#     residual = scaled_theory_temp - scaled_solved_temp
#     im3 = ax3.imshow(
#         residual,
#         cmap='coolwarm',
#         aspect='equal',
#         origin='lower',
#         extent=[0, scaled_domain[0], 0, scaled_domain[1]]
#     )
#     ax3.set_title("Residual (Theory - Solved)")
#     ax3.set_xlabel("X Coordinate (m)")
#     ax3.set_ylabel("Y Coordinate (m)")
#     cbar = fig.colorbar(im3, ax=ax3, label='Temperature Difference (K)')
#     im3.set_clim(vmin=-abs(residual).max(), vmax=abs(residual).max())
#
#     plt.tight_layout(rect=[0, 0, 1, 0.92])
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     print(f"✅ Temperature comparison plot saved to: {save_path}")
#     plt.close()
def plot_temperature_comparison(
        original_temp: np.ndarray,
        scaled_theory_temp: np.ndarray,
        scaled_solved_temp: np.ndarray,
        original_domain: Tuple[float, float],
        scaled_domain: Tuple[float, float],
        scales: Dict[str, float],
        save_path: str
):
    """对比：原始、理论缩放、真实求解温度场 + 残差"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"Temperature Field Comparison\nTime Scaling: {scales['time']:.4f} → Power Scaling: {scales['power']:.4f}",
        fontsize=14, fontweight="bold", y=0.95
    )

    # print(f'original_temp:{original_temp.min()}')
    # print(f'scaled_theory_temp:{scaled_theory_temp.min()}')
    # print(f'scaled_solved_temp:{scaled_solved_temp.min()}')

    # 1. 原始温度场
    ax0 = axes[0, 0]
    im0 = ax0.imshow(
        original_temp,
        cmap='jet',
        aspect='equal',
        origin='lower',
        extent=[0, original_domain[0], 0, original_domain[1]]
    )
    ax0.set_title("Original Temperature Field")
    ax0.set_xlabel("X Coordinate (m)")
    ax0.set_ylabel("Y Coordinate (m)")
    fig.colorbar(im0, ax=ax0, label='Temperature (K)')

    # 2. 理论缩放温度场
    ax1 = axes[0, 1]
    im1 = ax1.imshow(
        scaled_theory_temp,
        cmap='jet',
        aspect='equal',
        origin='lower',
        extent=[0, scaled_domain[0], 0, scaled_domain[1]]
    )
    ax1.set_title(f"Theory Scaled (T-scale: {scales['temperature']:.4f})")
    ax1.set_xlabel("X Coordinate (m)")
    ax1.set_ylabel("Y Coordinate (m)")
    fig.colorbar(im1, ax=ax1, label='Temperature (K)')

    # 3. 真实求解温度场
    ax2 = axes[1, 0]
    im2 = ax2.imshow(
        scaled_solved_temp,
        cmap='jet',
        aspect='equal',
        origin='lower',
        extent=[0, scaled_domain[0], 0, scaled_domain[1]]
    )
    ax2.set_title("Solved Scaled Temperature Field")
    ax2.set_xlabel("X Coordinate (m)")
    ax2.set_ylabel("Y Coordinate (m)")
    fig.colorbar(im2, ax=ax2, label='Temperature (K)')

    # 4. 残差（理论缩放 - 真实求解）
    ax3 = axes[1, 1]
    residual = scaled_solved_temp - scaled_theory_temp
    # print(f'residual:{residual.mean()}')
    # print(f'residual:{residual.std()}')
    im3 = ax3.imshow(
        residual,
        cmap='coolwarm',
        aspect='equal',
        origin='lower',
        extent=[0, scaled_domain[0], 0, scaled_domain[1]]
    )
    ax3.set_title("Residual (Theory - Solved)")
    ax3.set_xlabel("X Coordinate (m)")
    ax3.set_ylabel("Y Coordinate (m)")
    cbar = fig.colorbar(im3, ax=ax3, label='Temperature Difference (K)')
    im3.set_clim(vmin=-abs(residual).max(), vmax=abs(residual).max())  # 对称色标

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Temperature comparison plot saved to: {save_path}")
    plt.close()


# -------------------------- 5. 结果保存（含正交基日志） --------------------------
def save_all_results(
        output_dir: str,
        scaled_config: Dict,
        original_temp: np.ndarray,
        scaled_theory_temp: np.ndarray,
        scaled_solved_temp: np.ndarray,
        original_heat: np.ndarray,
        scaled_theory_heat: np.ndarray,
        scales: Dict[str, float],
        alpha: np.ndarray,
        coefficients: List[float],
        basis: List[np.ndarray]
) -> None:
    """保存核心结果（含标准正交基日志）"""
    os.makedirs(output_dir, exist_ok=True)

    # 保存Config（仅缩放后的）
    with open(os.path.join(output_dir, "scaled_sample_info.json"), "w", encoding="utf-8") as f:
        json.dump(scaled_config, f, indent=2, ensure_ascii=False)

    # 保存温度场（理论缩放 + 真实求解）
    np.save(os.path.join(output_dir, "scaled_theory_temperature.npy"), scaled_theory_temp)
    np.save(os.path.join(output_dir, "scaled_solved_temperature.npy"), scaled_solved_temp)

    # 保存热源矩阵（仅理论缩放的）
    np.save(os.path.join(output_dir, "scaled_theory_heat_source.npy"), scaled_theory_heat)

    # 保存量纲分析日志
    with open(os.path.join(output_dir, "dimensional_analysis.log"), "w", encoding="utf-8") as f:
        f.write("=== 量纲分析与缩放公式日志 ===\n\n")

        # 1. 记录标准正交基
        f.write("1. 标准正交基（满足κ不变约束，已正交化+归一化）：\n")
        dim_labels = ["α_M（质量）", "α_L（长度）", "α_t（时间）", "α_T（温度）"]
        for idx, vec in enumerate(basis, 1):
            vec_rounded = [round(float(x), 6) for x in vec]
            f.write(f"   基{idx}：{vec_rounded}\n")
            f.write(f"      → {dict(zip(dim_labels, vec_rounded))}\n")
            kappa_dot = np.dot(vec, np.array([1, 1, -3, -1]))
            f.write(f"      → 与κ量纲向量点积：{kappa_dot:.8f}（应接近0，验证约束满足）\n\n")

        # 2. 记录选定系数与α向量
        f.write("2. 选定正交基系数与α向量：\n")
        f.write(f"   选定系数：c1={coefficients[0]:.3f}, c2={coefficients[1]:.3f}, c3={coefficients[2]:.3f}\n")
        alpha_rounded = [round(float(x), 6) for x in alpha]
        f.write(f"   α向量：{alpha_rounded} → {dict(zip(dim_labels, alpha_rounded))}\n\n")

        # 3. 记录缩放系数
        f.write("3. 基础物理量缩放公式：\n")
        f.write(f"   质量：scale = exp(α_M) = {scales['mass']:.6f}\n")
        f.write(f"   长度：scale = exp(α_L) = {scales['length']:.6f}\n")
        f.write(f"   时间：scale = exp(α_t) = {scales['time']:.6f}\n")
        f.write(f"   温度：scale = exp(α_T) = {scales['temperature']:.6f}\n\n")

        # 4. 记录派生物理量缩放
        f.write("4. 派生物理量缩放公式：\n")
        f.write(f"   面积：scale = (长度)^2 = {scales['area']:.6f}\n")
        f.write(f"   总功率：scale = (质量·长度²)/时间³ = {scales['power']:.6f}\n")
        f.write(f"   功率密度：scale = 功率/面积 = {scales['power_density']:.6f}\n")
        f.write(f"   导热率：scale = (质量·长度)/(时间³·温度) = {scales['thermal_conductivity']:.6f}（约束，应为1）\n")

    print(f"\n✅ 核心结果保存至：{output_dir}")


# -------------------------- 6. 批量处理主流程 --------------------------
def process_single_coefficients(
        coefficients: List[float],
        input_dir: str,
        output_root: str,
        mesh_size: Tuple[int, int],
        basis: List[np.ndarray]  # 共享正交基，避免重复计算
) -> None:
    """处理单组系数的子函数（从main中拆分出来）"""
    print("\n" + "=" * 50)
    print(f"开始处理系数组：{coefficients}")
    print("=" * 50)

    # 计算α向量和缩放系数
    alpha = calculate_alpha_vector(basis, coefficients)
    scales = calculate_scaling_factors(alpha)

    # 加载原始数据（只加载一次，在主函数中完成）
    original_config, original_temp, original_heat, original_domain = load_original_data(input_dir)

    # 数据映射
    scaled_config = map_to_scaled_config(original_config, scales)
    scaled_theory_temp = map_to_scaled_temperature(original_temp, scales["temperature"])
    scaled_theory_heat = map_to_scaled_heat_source(original_heat, scales["power_density"])
    scaled_domain = tuple(scaled_config["layout_domain"])

    # 创建输出目录（按系数命名）
    coeff_str = "_".join([f"{c:.3f}" for c in coefficients])
    output_dir = os.path.join(output_root, f"mapped_coeffs_{coeff_str}")
    os.makedirs(output_dir, exist_ok=True)

    # 保存缩放后的Config
    scaled_json_path = os.path.join(output_dir, "scaled_sample_info.json")
    with open(scaled_json_path, "w", encoding="utf-8") as f:
        json.dump(scaled_config, f, indent=2, ensure_ascii=False)

    # 调用求解器
    scaled_solved_temp, scaled_solved_heat = solve_scaled_temperature_field(scaled_json_path, mesh_size)

    # 保存结果
    save_all_results(
        output_dir=output_dir,
        scaled_config=scaled_config,
        original_temp=original_temp,
        scaled_theory_temp=scaled_theory_temp,
        scaled_solved_temp=scaled_solved_temp,
        original_heat=original_heat,
        scaled_theory_heat=scaled_theory_heat,
        scales=scales,
        alpha=alpha,
        coefficients=coefficients,
        basis=basis
    )

    # 生成可视化对比图
    plot_layout_comparison(
        original_components=original_config["components"],
        scaled_components=scaled_config["components"],
        original_domain=original_domain,
        scaled_domain=scaled_domain,
        mesh_size=mesh_size,
        save_path=os.path.join(output_dir, "layout_comparison.png")
    )
    plot_heat_source_comparison(
        original_heat=original_heat,
        scaled_theory_heat=scaled_theory_heat,
        original_domain=original_domain,
        scaled_domain=scaled_domain,
        original_cooling=original_config["cooling_lines"],
        scaled_cooling=scaled_config["cooling_lines"],
        save_path=os.path.join(output_dir, "heat_source_comparison.png")
    )
    plot_temperature_comparison(
        original_temp=original_temp,
        scaled_theory_temp=scaled_theory_temp,
        scaled_solved_temp=scaled_solved_temp,
        original_domain=original_domain,
        scaled_domain=scaled_domain,
        scales=scales,
        save_path=os.path.join(output_dir, "temperature_comparison.png")
    )

    print(f"✅ 系数组 {coefficients} 处理完成")


def main(
        input_dir: str,
        output_root: str,
        coefficient_groups: List[List[float]],  # 多组系数（每组3个值）
        mesh_size: Tuple[int, int] = (256, 256)
) -> None:
    print("=" * 70)
    print(f"批量处理量纲分析流程（共{len(coefficient_groups)}组系数）")
    print("=" * 70)

    # 1. 生成正交基（只计算一次，所有系数组共享）
    kappa_dim = define_dimensional_constraints()
    basis = find_orthogonal_basis(kappa_dim)

    # 2. 预加载原始数据（只加载一次，避免重复IO）
    original_config, original_temp, original_heat, original_domain = load_original_data(input_dir)

    # 3. 循环处理每组系数
    for i, coefficients in enumerate(coefficient_groups, 1):
        print(f"\n\n===== 处理第{i}/{len(coefficient_groups)}组系数 =====")
        process_single_coefficients(
            coefficients=coefficients,
            input_dir=input_dir,
            output_root=output_root,
            mesh_size=mesh_size,
            basis=basis  # 传递共享的正交基
        )

    print("\n" + "=" * 70)
    print(f"🎉 所有{len(coefficient_groups)}组系数处理完成")
    print("=" * 70)


if __name__ == "__main__":
    # 配置参数：输入多组系数（每组3个值）
    INPUT_DIR = "./heat_dataset_new_new/sample_0002"  # 原始数据目录
    OUTPUT_ROOT = "./batch_orthogonal_mapping"  # 批量结果保存根目录
    # 这里可以输入任意数量的系数组，每组包含3个浮点数
    COEFFICIENT_GROUPS = [
        [0.2, 0.5, 1],  # 第1组系数
        [0.1, -0.1, 0.3],  # 第2组系数
        [0.5, 0.3, 0.4],  # 第3组系数（恒等变换）
        [-0.3, 0.2, -0.2],  # 第4组系数
        [-10, 10, 10]  # 第4组系数
    ]
    MESH_SIZE = (256, 256)  # 温度场尺寸

    main(
        input_dir=INPUT_DIR,
        output_root=OUTPUT_ROOT,
        coefficient_groups=COEFFICIENT_GROUPS,
        mesh_size=MESH_SIZE
    )

# import os
# import shutil
#
#
# # 其他原有导入...
#
# # -------------------------- 新增：遍历所有基础样本，批量变换 --------------------------
# def batch_transform_base_samples(
#         base_samples_dir: str,  # 基础样本根目录（./small_base_samples）
#         output_root: str,  # 小数据集保存根目录（./final_small_dataset）
#         coefficient_groups: List[List[float]],  # 小幅度系数组
#         mesh_size: Tuple[int, int] = (256, 256)
# ) -> None:
#     """对所有基础样本，应用多组量纲变换，生成小数据集"""
#     # 1. 生成正交基（只计算一次，所有样本共享）
#     kappa_dim = define_dimensional_constraints()
#     basis = find_orthogonal_basis(kappa_dim)
#
#     # 2. 获取所有基础样本目录
#     base_sample_dirs = [d for d in os.listdir(base_samples_dir)
#                         if d.startswith("sample_") and os.path.isdir(os.path.join(base_samples_dir, d))]
#     if len(base_sample_dirs) == 0:
#         raise FileNotFoundError(f"基础样本目录 {base_samples_dir} 中无有效样本")
#     print(f"发现 {len(base_sample_dirs)} 个基础样本，开始批量变换...")
#
#     # 3. 遍历每个基础样本
#     for base_idx, base_sample_dir in enumerate(base_sample_dirs, 1):
#         base_sample_path = os.path.join(base_samples_dir, base_sample_dir)
#         print(f"\n=== 处理第 {base_idx}/{len(base_sample_dirs)} 个基础样本：{base_sample_dir} ===")
#
#         # 4. 遍历每组小幅度系数，生成变体样本
#         for coeff_idx, coefficients in enumerate(coefficient_groups, 1):
#             # 生成当前变体的输出目录（命名：基础样本ID_系数组ID）
#             coeff_str = "_".join([f"{c:.3f}" for c in coefficients])
#             variant_output_dir = os.path.join(
#                 output_root,
#                 f"{base_sample_dir}_coeff_{coeff_idx}_{coeff_str}"
#             )
#             os.makedirs(variant_output_dir, exist_ok=True)
#
#             # 5. 调用现有逻辑，对当前基础样本应用量纲变换
#             try:
#                 # 加载基础样本数据
#                 original_config, original_temp, original_heat, original_domain = load_original_data(base_sample_path)
#
#                 # 计算α向量和缩放系数
#                 alpha = calculate_alpha_vector(basis, coefficients)
#                 scales = calculate_scaling_factors(alpha)
#
#                 # 验证变换后是否仍属于小分布（关键！避免超出小范围）
#                 scaled_domain = tuple([x * scales["length"] for x in original_domain])
#                 scaled_temp_min = original_temp.min() * scales["temperature"]
#                 scaled_temp_max = original_temp.max() * scales["temperature"]
#
#                 # 检查布局域是否在小分布范围（0.8-1.2m）
#                 assert all(0.8 <= x <= 1.2 for x in scaled_domain), \
#                     f"变换后布局域 {scaled_domain} 超出小分布范围（0.8-1.2m），跳过该系数"
#                 # 检查温度是否在小分布范围（268-275K）
#                 assert 268 <= scaled_temp_min and scaled_temp_max <= 275, \
#                     f"变换后温度 {[scaled_temp_min, scaled_temp_max]} 超出小分布范围（268-275K），跳过该系数"
#
#                 # 6. 数据映射与求解（复用原有逻辑）
#                 scaled_config = map_to_scaled_config(original_config, scales)
#                 scaled_theory_temp = map_to_scaled_temperature(original_temp, scales["temperature"])
#                 scaled_theory_heat = map_to_scaled_heat_source(original_heat, scales["power_density"])
#
#                 # 保存缩放后的Config
#                 scaled_json_path = os.path.join(variant_output_dir, "sample_info.json")  # 统一命名为sample_info.json
#                 with open(scaled_json_path, "w", encoding="utf-8") as f:
#                     json.dump(scaled_config, f, indent=2, ensure_ascii=False)
#
#                 # 求解真实温度场（复用原有逻辑）
#                 scaled_solved_temp, scaled_solved_heat = solve_scaled_temperature_field(scaled_json_path, mesh_size)
#
#                 # 7. 保存最终样本文件（温度场、热源矩阵，与基础样本格式一致）
#                 np.save(os.path.join(variant_output_dir, "temperature.npy"), scaled_solved_temp)
#                 np.save(os.path.join(variant_output_dir, "heat_source.npy"), scaled_solved_heat)
#
#                 print(f"✅ 系数组 {coeff_idx} 变换完成，保存至：{variant_output_dir}")
#
#             except Exception as e:
#                 print(f"❌ 系数组 {coeff_idx} 处理失败：{str(e)}，跳过")
#                 continue
#
#     print(f"\n🎉 所有基础样本批量变换完成，小数据集保存至：{output_root}")
#
#
# # -------------------------- 修改main函数，调用批量变换逻辑 --------------------------
# if __name__ == "__main__":
#     # 配置参数：重点是“小幅度系数组”和路径
#     config = {
#         "base_samples_dir": "./small_base_samples",  # 步骤1生成的基础样本目录
#         "output_root": "./final_small_dataset",  # 最终小数据集保存目录
#         # 小幅度系数组：取值范围[-0.2, 0.2]，确保变换后仍在小分布内
#         "coefficient_groups": [
#             [0.1, 0.05, 0.08],  # 组1：小幅度扩展
#             [-0.05, 0.1, -0.03],  # 组2：小幅度收缩
#             [0.08, -0.06, 0.1],  # 组3：混合小幅度
#             [-0.1, -0.08, 0.05],  # 组4：小幅度反向
#             [0.03, 0.12, -0.07],  # 组5：小幅度正向
#             [-0.07, 0.04, 0.1],  # 组6：混合小幅度
#             [0.12, -0.09, 0.02],  # 组7：小幅度扩展+收缩
#             [-0.09, -0.05, 0.08],  # 组8：小幅度反向
#             [0.06, 0.08, -0.1],  # 组9：混合小幅度
#             [-0.04, 0.1, 0.06]  # 组10：小幅度正向
#         ],
#         "mesh_size": (256, 256)
#     }
#
#     # 调用批量变换函数，生成小数据集
#     batch_transform_base_samples(
#         base_samples_dir=config["base_samples_dir"],
#         output_root=config["output_root"],
#         coefficient_groups=config["coefficient_groups"],
#         mesh_size=config["mesh_size"]
#     )