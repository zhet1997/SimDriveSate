#!/usr/bin/env python3
"""
PMSDF 参数调优工具

测试不同参数组合对 PMSDF 的影响，生成对比可视化。

使用方法：
    python scripts/tune_pmsdf_params.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def compute_alpha(power_density, L_REF, K_THERMAL, DELTA_T, ALPHA_MAX):
    """计算尖锐度系数 α_i"""
    pi_i = (power_density * L_REF) / (K_THERMAL * DELTA_T)
    alpha_i = 1.0 + (ALPHA_MAX - 1.0) * (1.0 - np.exp(-pi_i))
    return alpha_i, pi_i


def visualize_parameter_effects():
    """可视化参数对 α_i 的影响"""
    
    # 功率密度范围
    power_range = np.logspace(2, 5, 100)  # 100 到 100000 W/m²
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 默认参数
    L_REF_base = 0.1
    K_THERMAL_base = 200
    DELTA_T_base = 100
    ALPHA_MAX_base = 5
    
    # 1. ALPHA_MAX 的影响
    ax = axes[0, 0]
    for alpha_max in [5, 10, 20, 50, 100]:
        alphas = [compute_alpha(p, L_REF_base, K_THERMAL_base, DELTA_T_base, alpha_max)[0] 
                  for p in power_range]
        ax.plot(power_range, alphas, linewidth=2, label=f'ALPHA_MAX={alpha_max}')
    
    ax.set_xscale('log')
    ax.set_xlabel('功率密度 (W/m²)', fontsize=12)
    ax.set_ylabel('尖锐度系数 α_i', fontsize=12)
    ax.set_title('ALPHA_MAX 的影响\n(L_REF=0.1, K=200, ΔT=100)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1, color='red', linestyle='--', linewidth=1, alpha=0.5)
    
    # 2. L_REF 的影响
    ax = axes[0, 1]
    for l_ref in [0.1, 0.5, 1.0, 2.0, 5.0]:
        alphas = [compute_alpha(p, l_ref, K_THERMAL_base, DELTA_T_base, ALPHA_MAX_base)[0] 
                  for p in power_range]
        ax.plot(power_range, alphas, linewidth=2, label=f'L_REF={l_ref}')
    
    ax.set_xscale('log')
    ax.set_xlabel('功率密度 (W/m²)', fontsize=12)
    ax.set_ylabel('尖锐度系数 α_i', fontsize=12)
    ax.set_title('L_REF 的影响\n(ALPHA_MAX=5, K=200, ΔT=100)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1, color='red', linestyle='--', linewidth=1, alpha=0.5)
    
    # 3. K_THERMAL 的影响
    ax = axes[1, 0]
    for k in [50, 100, 200, 400]:
        alphas = [compute_alpha(p, L_REF_base, k, DELTA_T_base, ALPHA_MAX_base)[0] 
                  for p in power_range]
        ax.plot(power_range, alphas, linewidth=2, label=f'K_THERMAL={k}')
    
    ax.set_xscale('log')
    ax.set_xlabel('功率密度 (W/m²)', fontsize=12)
    ax.set_ylabel('尖锐度系数 α_i', fontsize=12)
    ax.set_title('K_THERMAL 的影响\n(ALPHA_MAX=5, L_REF=0.1, ΔT=100)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1, color='red', linestyle='--', linewidth=1, alpha=0.5)
    
    # 4. 组合效果对比
    ax = axes[1, 1]
    
    # 当前参数
    alphas_current = [compute_alpha(p, 0.1, 200, 100, 5)[0] for p in power_range]
    ax.plot(power_range, alphas_current, linewidth=3, label='当前参数\n(L=0.1, α_max=5)', linestyle='--')
    
    # 推荐参数1：保守
    alphas_rec1 = [compute_alpha(p, 0.5, 200, 100, 10)[0] for p in power_range]
    ax.plot(power_range, alphas_rec1, linewidth=3, label='推荐1-保守\n(L=0.5, α_max=10)')
    
    # 推荐参数2：中等
    alphas_rec2 = [compute_alpha(p, 1.0, 200, 100, 20)[0] for p in power_range]
    ax.plot(power_range, alphas_rec2, linewidth=3, label='推荐2-中等\n(L=1.0, α_max=20)')
    
    # 推荐参数3：强烈
    alphas_rec3 = [compute_alpha(p, 5.0, 200, 100, 100)[0] for p in power_range]
    ax.plot(power_range, alphas_rec3, linewidth=3, label='推荐3-强烈\n(L=5.0, α_max=100)')
    
    ax.set_xscale('log')
    ax.set_xlabel('功率密度 (W/m²)', fontsize=12)
    ax.set_ylabel('尖锐度系数 α_i', fontsize=12)
    ax.set_title('推荐参数组合对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1, color='red', linestyle='--', linewidth=1, alpha=0.5)
    
    plt.tight_layout()
    output_path = Path('docs/pmsdf_parameter_tuning.png')
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 参数调优可视化已保存: {output_path}")
    plt.close()


def generate_lookup_table():
    """生成参数查询表"""
    print("\n" + "="*80)
    print("PMSDF 参数快速查询表")
    print("="*80)
    
    power_densities = [100, 500, 1000, 5000, 10000]
    
    configs = [
        ("当前参数", 0.1, 200, 100, 5),
        ("推荐1-保守", 0.5, 200, 100, 10),
        ("推荐2-中等", 1.0, 200, 100, 20),
        ("推荐3-强烈", 5.0, 200, 100, 100),
    ]
    
    print("\n功率密度 (W/m²): ", end="")
    for p in power_densities:
        print(f"{p:>10}", end="")
    print()
    print("-" * 80)
    
    for name, L_REF, K_THERMAL, DELTA_T, ALPHA_MAX in configs:
        print(f"\n{name:20} (L={L_REF}, α_max={ALPHA_MAX})")
        print(f"  α_i 值:            ", end="")
        for p in power_densities:
            alpha, pi = compute_alpha(p, L_REF, K_THERMAL, DELTA_T, ALPHA_MAX)
            print(f"{alpha:>10.4f}", end="")
        print()
        
        print(f"  内部放大倍数:      ", end="")
        for p in power_densities:
            alpha, pi = compute_alpha(p, L_REF, K_THERMAL, DELTA_T, ALPHA_MAX)
            print(f"{alpha:>10.2f}x", end="")
        print()
    
    print("\n" + "="*80)
    print("\n说明：")
    print("  - α_i = 1 表示无调制（与原始SDF相同）")
    print("  - α_i > 1 表示元件内部距离被放大 α_i 倍")
    print("  - 推荐使 α_i 在 1.5-5.0 范围内获得明显可视化效果")
    print("="*80)


def estimate_difference():
    """估算差异大小"""
    print("\n" + "="*80)
    print("差异大小估算")
    print("="*80)
    
    # 假设典型SDF内部值
    typical_sdf_inside = -0.05  # 元件内部典型距离值
    
    print(f"\n假设元件内部 SDF 值为: {typical_sdf_inside}")
    print("\n不同参数配置下的 PMSDF 值和差异：")
    print("-" * 80)
    
    configs = [
        ("当前参数", 0.1, 200, 100, 5, 1000),
        ("推荐1-保守", 0.5, 200, 100, 10, 1000),
        ("推荐2-中等", 1.0, 200, 100, 20, 1000),
        ("推荐3-强烈", 5.0, 200, 100, 100, 1000),
    ]
    
    print(f"{'配置':<20} {'α_i':>8} {'PMSDF内部':>12} {'差异':>12} {'差异倍数':>12}")
    print("-" * 80)
    
    base_diff = None
    for name, L_REF, K_THERMAL, DELTA_T, ALPHA_MAX, power in configs:
        alpha, pi = compute_alpha(power, L_REF, K_THERMAL, DELTA_T, ALPHA_MAX)
        pmsdf_inside = -alpha * abs(typical_sdf_inside)  # 内部被放大
        diff = abs(pmsdf_inside - typical_sdf_inside)
        
        if base_diff is None:
            base_diff = diff
            ratio = 1.0
        else:
            ratio = diff / base_diff
        
        print(f"{name:<20} {alpha:>8.4f} {pmsdf_inside:>12.6f} {diff:>12.6f} {ratio:>11.1f}x")
    
    print("="*80)


def main():
    print("PMSDF 参数调优工具")
    print("="*80)
    
    # 1. 生成可视化
    print("\n1. 生成参数影响可视化...")
    visualize_parameter_effects()
    
    # 2. 生成查询表
    print("\n2. 生成参数查询表...")
    generate_lookup_table()
    
    # 3. 估算差异
    print("\n3. 估算差异大小...")
    estimate_difference()
    
    print("\n" + "="*80)
    print("调优完成！")
    print("\n下一步：")
    print("  1. 查看可视化图表: docs/pmsdf_parameter_tuning.png")
    print("  2. 阅读详细指南: docs/PMSDF_PARAMETERS_GUIDE.md")
    print("  3. 修改参数: simdrivesate/utils/postprocessing.py 行 393-397")
    print("  4. 重新生成数据: python scripts/dataset_generation.py --config config.yaml --only-preprocess")
    print("="*80)


if __name__ == "__main__":
    main()
