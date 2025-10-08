import numpy as np
import os
import json
# ⭐ 新增：导入绘图库matplotlib
import matplotlib.pyplot as plt


def plot_error_distribution(errors, save_path="error_distribution_with_validity.png"):
    """
    绘制误差分布直方图，用颜色区分「合格（error < 1%）」和「不合格（error ≥ 1%）」样本
    :param errors: 所有样本的相对误差列表（%）
    :param save_path: 图片保存路径
    """
    if not errors:
        print("无误差数据，跳过绘图")
        return

    # 拆分「合格误差」和「不合格误差」
    valid_errors = [e for e in errors if e < 1.0]  # 合格：误差 < 1%
    invalid_errors = [e for e in errors if e >= 1.0]  # 不合格：误差 ≥ 1%

    plt.figure(figsize=(12, 7))  # 放大图表，提升可读性

    # 绘制「合格样本」直方图（绿色，代表“有效”）
    plt.hist(
        valid_errors,
        bins=20,
        range=(0, max(errors)),  # 保持x轴范围与整体一致
        color='#4CAF50',  # 绿色（合格的视觉暗示）
        edgecolor='black',  # 黑色边框，增强柱子轮廓
        alpha=0.7,  # 透明度，避免颜色过厚重
        label='Valid (Error < 1%)'
    )

    # 绘制「不合格样本」直方图（红色，代表“警示”）
    plt.hist(
        invalid_errors,
        bins=20,
        range=(0, max(errors)),
        color='#F44336',  # 红色（不合格的视觉暗示）
        edgecolor='black',
        alpha=0.7,
        label='Invalid (Error ≥ 1%)'
    )

    # 添加「合格阈值线」（红色虚线，明确1%的界限）
    plt.axvline(
        x=1.0,
        color='red',
        linestyle='--',
        linewidth=2,
        label='Acceptance Threshold (Error < 1%)'
    )

    # 设置坐标轴、标题、图例（保持英文学术规范）
    plt.xlabel('Relative Error (%)', fontsize=13)
    plt.ylabel('Number of Samples', fontsize=13)
    plt.title('Energy Conservation Verification - Valid vs Invalid Error Distribution',
              fontsize=15, pad=20)
    plt.legend(fontsize=11)  # 图例区分“合格”“不合格”
    plt.grid(axis='y', alpha=0.3)  # y轴网格，辅助看数量

    # 保存高清图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n区分合格/不合格的误差分布图已保存至：{os.path.abspath(save_path)}")

def validate_energy_conservation(heat_source, temperature, k, dx, dy):
    """验证单个样本的能量守恒（面热源假设，单位 W/m²）"""
    # 1. 计算总热源功率（面积分：Σ(热源密度 × 网格面积)）
    total_power = np.sum(heat_source) * dx * dy

    # 2. 计算四边界热通量（法向向外为正，傅里叶定律 q = -k∇T）
    rows, cols = temperature.shape
    total_heat_flux = 0.0

    # 上边界 (y = 0, 法向向外为 -y 方向)
    dT_dy_top = (temperature[0, :] - temperature[1, :]) / dy  # 向前差分
    heat_flux_top = np.sum(-k * dT_dy_top) * dx
    total_heat_flux += heat_flux_top

    # 下边界 (y = max, 法向向外为 +y 方向)
    dT_dy_bottom = (temperature[-1, :] - temperature[-2, :]) / dy  # 向后差分
    heat_flux_bottom = np.sum(-k * dT_dy_bottom) * dx
    total_heat_flux += heat_flux_bottom

    # 左边界 (x = 0, 法向向外为 -x 方向)
    dT_dx_left = (temperature[:, 0] - temperature[:, 1]) / dx  # 向前差分
    heat_flux_left = np.sum(-k * dT_dx_left) * dy
    total_heat_flux += heat_flux_left

    # 右边界 (x = max, 法向向外为 +x 方向)
    dT_dx_right = (temperature[:, -1] - temperature[:, -2]) / dx  # 向后差分
    heat_flux_right = np.sum(-k * dT_dx_right) * dy
    total_heat_flux += heat_flux_right

    # 3. 计算相对误差
    if abs(total_power) < 1e-10:  # 避免除零（鲁棒处理）
        relative_error = 0.0 if abs(total_heat_flux) < 1e-10 else 100.0
    else:
        relative_error = abs(total_power - total_heat_flux) / abs(total_power) * 100

    return float(total_power), float(total_heat_flux), float(relative_error)


def validate_all_samples(dataset_dir, k=1.155):
    """验证数据集所有样本的能量守恒"""
    results = []
    sample_dirs = sorted([d for d in os.listdir(dataset_dir)
                          if os.path.isdir(os.path.join(dataset_dir, d)) and d.startswith('sample_')])

    total_samples = len(sample_dirs)
    print(f"开始验证 {total_samples} 个样本...")

    for idx, sample_dir in enumerate(sample_dirs, 1):
        sample_path = os.path.join(dataset_dir, sample_dir)
        try:
            # 读取配置文件
            info_path = os.path.join(sample_path, "sample_info.json")
            if not os.path.exists(info_path):
                print(f"样本 {sample_dir} 缺少配置文件，跳过")
                continue

            with open(info_path, 'r') as f:
                config = json.load(f)

            # 获取布局域尺寸（假设正方形）
            layout_domain = config.get("layout_domain", [1.0, 1.0])
            domain_size = float(layout_domain[0])  # 确保是标量

            # 获取网格尺寸
            grid_info = config.get("mesh_size", [1024, 1024])
            grid_cols, grid_rows = grid_info[0], grid_info[1]

            dx = domain_size / grid_cols
            dy = domain_size / grid_rows

            # 读取数据文件
            heat_source_path = os.path.join(sample_path, "heat_source.npy")
            temperature_path = os.path.join(sample_path, "temperature.npy")

            if not (os.path.exists(heat_source_path) and os.path.exists(temperature_path)):
                print(f"样本 {sample_dir} 缺少数据文件，跳过")
                continue

            heat_source = np.load(heat_source_path)
            temperature = np.load(temperature_path)

            # 验证数据维度一致性
            if heat_source.shape != temperature.shape:
                print(f"样本 {sample_dir} 数据维度不匹配，跳过")
                continue

            # 执行能量守恒验证
            power, flux, error = validate_energy_conservation(heat_source, temperature, k, dx, dy)

            results.append({
                "sample_id": sample_dir,
                "total_power (W)": round(power, 6),
                "total_heat_flux (W)": round(flux, 6),
                "relative_error (%)": round(error, 6),
                "is_valid": error < 1.0
            })

            # 打印进度
            if idx % 100 == 0:
                print(f"已完成 {idx}/{total_samples} 个样本验证")

        except Exception as e:
            print(f"样本 {sample_dir} 验证失败：{str(e)}")
            continue

    return results


def analyze_results(results):
    """分析验证结果（含误差统计 + 调用绘图）"""
    if not results:
        print("没有验证结果")
        return

    errors = [r["relative_error (%)"] for r in results]
    valid_samples = [r for r in results if r["is_valid"]]

    # 打印统计信息
    print("\n===== 能量守恒验证结果 =====")
    print(f"总样本数: {len(results)}")
    print(f"合格样本数 (误差<1%): {len(valid_samples)}")
    print(f"合格率: {len(valid_samples) / len(results) * 100:.2f}%")
    print(f"最大误差: {max(errors):.6f}%")
    print(f"最小误差: {min(errors):.6f}%")
    print(f"平均误差: {np.mean(errors):.6f}%")
    print(f"误差标准差: {np.std(errors):.6f}%")

    # 统计误差分布
    error_ranges = [(0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 5.0), (5.0, float('inf'))]
    print("\n===== 误差区间分布 =====")
    for min_err, max_err in error_ranges:
        count = sum(1 for e in errors if min_err <= e < max_err)
        print(f"误差 [{min_err}, {max_err})%: {count} 个样本 ({count / len(results) * 100:.1f}%)")

    # ⭐ 新增：调用绘图函数（用errors数据生成图表）
    plot_error_distribution(errors)


if __name__ == "__main__":
    # 配置参数
    dataset_dir = "heat_dataset_new_9_12"
    thermal_conductivity = 1.155

    # 执行验证
    results = validate_all_samples(dataset_dir, k=thermal_conductivity)

    # 分析结果（会自动调用绘图）
    analyze_results(results)

    # 保存详细结果
    with open("energy_validation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n详细结果已保存至 energy_validation_results.json")