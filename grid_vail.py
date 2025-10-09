import numpy as np
import os
import json
import random
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
import sys

# 最新的完整版那代码9.12
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)

# 导入生成逻辑依赖（需与原生成环境一致）
from SeqLS import SeqLS
from test_fenicsx_solver_new import TemperatureFieldSolver
from utils import compute_sdf, compute_cooling_sdf


def load_sample_params(sample_dir: str) -> Dict:
    """从样本目录读取生成参数（确保完全复刻）"""
    info_path = os.path.join(sample_dir, "sample_info.json")
    if not os.path.exists(info_path):
        raise FileNotFoundError(f"样本 {sample_dir} 缺少配置文件")

    with open(info_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    return {
        "layout_domain": tuple(config["layout_domain"]),  # 布局域尺寸（x,y）
        "components": config["components"],  # 元件参数
        "cooling_lines": config["cooling_lines"],  # 散热线参数
        "material_kappa": config["material_kappa"],  # 导热系数
        "boundary_temperature": config["boundary_temperature"],  # 散热口温度
        "component_count": config["component_count"]  # 元件数量
    }


def load_existing_1024_temp(sample_path: str) -> Tuple[np.ndarray, float, float]:
    """读取已有样本的1024×1024温度场（作为基准），传入完整路径"""
    # 生成完整路径并打印，方便调试
    temp_path = os.path.join(sample_path, "temperature.npy")
    print(f"检查1024温度场文件路径：{temp_path}")  # 新增：打印实际路径，方便核对

    if not os.path.exists(temp_path):
        raise FileNotFoundError(f"文件不存在！路径：{temp_path}")
    if os.path.getsize(temp_path) == 0:
        raise ValueError(f"文件为空！路径：{temp_path}")

    temp_grid = np.load(temp_path).astype(np.float32)
    max_temp = np.max(temp_grid)
    avg_temp = np.mean(temp_grid)
    return temp_grid, max_temp, avg_temp


def regenerate_with_mesh_size(sample_params: Dict, mesh_size: Tuple[int, int], sample_path: str) -> Tuple[
    np.ndarray, float, float]:
    """
    生成指定网格尺寸的温度场：
    - 1024×1024 → 直接读取已有文件（需传入完整路径）
    - 512×512 / 768×768 → 重新求解
    """
    domain_size = sample_params["layout_domain"][0]
    kappa = sample_params["material_kappa"]
    cooling_temp = sample_params["boundary_temperature"]
    mesh_N, mesh_M = mesh_size

    # 1024×1024 → 直接读已有结果（使用完整路径）
    if mesh_size == (1024, 1024):
        return load_existing_1024_temp(sample_path)  # 修正：传入完整路径

    # 512×512 / 768×768 → 重新求解
    temp_solver = TemperatureFieldSolver(
        layout_domain=(domain_size, domain_size),
        mesh_size=mesh_size,
        u0=cooling_temp,
        tolerance=1e-8,
        kappa=kappa
    )

    bcs = [line["endpoints"] for line in sample_params["cooling_lines"]]
    temp_solver.set_boundary_conditions(bcs)

    heat_sources = []
    for comp in sample_params["components"]:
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
            src["rotation"] = comp["rotation"]
        heat_sources.append(src)
    temp_solver.generate_source_matrix(heat_sources)

    u_sol, V = temp_solver.solve()

    dof_coords = V.tabulate_dof_coordinates()
    x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
    solution_values = u_sol.x.array

    x_grid = np.linspace(0, domain_size, mesh_M)
    y_grid = np.linspace(0, domain_size, mesh_N)
    X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')

    from scipy.interpolate import griddata
    temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
    temp_grid[np.isnan(temp_grid)] = cooling_temp

    max_temp = np.max(temp_grid)
    avg_temp = np.mean(temp_grid)

    return temp_grid, max_temp, avg_temp


def analyze_single_sample(dataset_dir: str, sample_dir: str):
    """分析单个样本的网格收敛性（复用1024结果）"""
    # 生成样本的完整路径（dataset_dir + sample_dir）
    sample_path = os.path.join(dataset_dir, sample_dir)
    print(f"\n===== 开始分析样本：{sample_dir} =====")
    print(f"样本完整路径：{sample_path}")  # 新增：打印完整路径，确认正确性

    try:
        sample_params = load_sample_params(sample_path)
        component_count = sample_params["component_count"]
        print(f"样本 {sample_dir} 包含 {component_count} 个元件")
    except Exception as e:
        print(f"读取样本参数失败：{str(e)}")
        return

    mesh_sizes = [
        (512, 512),  # 重新求解
        (768, 768),  # 重新求解
        (1024, 1024)  # 读取已有
    ]
    mesh_labels = ["512×512", "768×768", "1024×1024"]
    results = []

    print("开始生成/读取不同网格的温度场...")
    for idx, (mesh_size, mesh_label) in enumerate(zip(mesh_sizes, mesh_labels), 1):
        print(f"处理 {mesh_label}（{idx}/{len(mesh_sizes)}）...")
        try:
            # 修正：传入完整路径sample_path，而非目录名sample_dir
            temp_grid, max_temp, avg_temp = regenerate_with_mesh_size(
                sample_params, mesh_size, sample_path
            )
            results.append({
                "mesh_label": mesh_label,
                "mesh_size": mesh_size,
                "max_temp": max_temp,
                "avg_temp": avg_temp,
                "temp_grid": temp_grid
            })
        except Exception as e:
            print(f"{mesh_label} 处理失败：{str(e)}")
            return

    base_result = results[-1]  # 1024×1024为基准
    base_max_temp = base_result["max_temp"]
    base_avg_temp = base_result["avg_temp"]

    convergence_data = []
    print("\n===== 网格无关性验证结果 =====")
    print(f"基准网格：{base_result['mesh_label']}（读取已有结果）")
    print(f"基准最高温度：{base_max_temp:.4f} K")
    print(f"基准平均温度：{base_avg_temp:.4f} K\n")

    for res in results[:-1]:
        max_temp_err = abs(res["max_temp"] - base_max_temp) / base_max_temp * 100
        avg_temp_err = abs(res["avg_temp"] - base_avg_temp) / base_avg_temp * 100
        convergence_data.append({
            "mesh_label": res["mesh_label"],
            "max_temp_err": max_temp_err,
            "avg_temp_err": avg_temp_err
        })
        print(f"{res['mesh_label']}：")
        print(f"  最高温度误差：{max_temp_err:.4f}%")
        print(f"  平均温度误差：{avg_temp_err:.4f}%")

    plt.figure(figsize=(10, 6))
    mesh_res = [int(label.split('×')[0]) for label in mesh_labels[:-1]]
    max_errs = [d["max_temp_err"] for d in convergence_data]
    avg_errs = [d["avg_temp_err"] for d in convergence_data]

    # 图例：中文→英文（学术规范表述）
    plt.plot(mesh_res, max_errs, 'o-', color='#F44336', linewidth=2, label='Maximum Temperature Relative Error')
    plt.plot(mesh_res, avg_errs, 's-', color='#4CAF50', linewidth=2, label='Average Temperature Relative Error')
    plt.axhline(y=0.5, color='gray', linestyle='--', label='Convergence Threshold (0.5%)')

    # 坐标轴标签：中文→英文
    plt.xlabel('Grid Resolution (Number of Grid Points per Side)', fontsize=12)
    plt.ylabel('Relative Error (%)', fontsize=12)

    # 标题：中文→英文（保留元件数量和样本ID变量）
    plt.title(f'{component_count} Components - Grid Convergence Validation (Sample: {sample_dir})', fontsize=14)

    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.savefig(f'grid_convergence_{component_count}comp_{sample_dir}.png', dpi=300, bbox_inches='tight')
    print(f"\n收敛曲线已保存至 grid_convergence_{component_count}comp_{sample_dir}.png")

    final_max_err = convergence_data[-1]["max_temp_err"]
    final_avg_err = convergence_data[-1]["avg_temp_err"]
    if final_max_err < 0.5 and final_avg_err < 0.5:
        print("\n结论：网格已收敛（768×768相对1024×1024的误差<0.5%）")
        print(f"该样本采用1024×1024网格时，结果满足网格无关性要求")
    else:
        print("\n结论：网格未完全收敛（误差>0.5%），建议确认是否需要更高分辨率")


def group_samples_by_component_count(dataset_dir: str) -> Dict[int, List[str]]:
    """按元件数量分组样本（10-20个元件）"""
    sample_dirs = [
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d)) and d.startswith('sample_')
    ]
    if not sample_dirs:
        raise ValueError("未找到样本目录")

    component_counts = range(10, 21)
    sample_groups = {count: [] for count in component_counts}

    for sample_dir in sample_dirs:
        try:
            info_path = os.path.join(dataset_dir, sample_dir, "sample_info.json")
            with open(info_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            count = config.get("component_count")
            if count in sample_groups:
                sample_groups[count].append(sample_dir)
        except Exception as e:
            print(f"处理样本 {sample_dir} 时出错：{str(e)}，已跳过")
            continue

    for count in component_counts:
        if not sample_groups[count]:
            print(f"警告：未找到包含 {count} 个元件的样本")
    return sample_groups


if __name__ == "__main__":
    # 建议使用绝对路径，避免相对路径导致的问题
    dataset_dir = "/data/zxr/inr/SimDriveSate/heat_dataset_new_9_12"  # 替换为实际绝对路径
    component_counts = range(10, 21)

    print("开始按元件数量分组样本...")
    sample_groups = group_samples_by_component_count(dataset_dir)

    for count in component_counts:
        samples = sample_groups.get(count, [])
        if not samples:
            print(f"跳过 {count} 个元件的验证：无可用样本")
            continue

        selected_sample = random.choice(samples)
        analyze_single_sample(dataset_dir, selected_sample)

    print("\n===== 所有样本验证完成 =====")
