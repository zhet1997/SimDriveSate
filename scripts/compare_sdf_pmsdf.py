#!/usr/bin/env python3
"""
SDF与PMSDF对比分析脚本

比较普通符号距离场(SDF)与功率调制符号距离场(PMSDF)的差异，
并生成可视化分析图表。

使用方法：
    python scripts/compare_sdf_pmsdf.py my_dataset_20251216/samples/sample_0000
    python scripts/compare_sdf_pmsdf.py my_dataset_20251216/samples --all
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_sample_data(sample_dir: Path):
    """加载样本数据"""
    # 读取样本定义
    sample_def_path = sample_dir / "sample_definition.json"
    if not sample_def_path.exists():
        raise FileNotFoundError(f"找不到样本定义: {sample_def_path}")
    
    with open(sample_def_path, 'r') as f:
        sample_def = json.load(f)
    
    # 提取布局域
    layout_domain_data = sample_def['layout_domain']
    if isinstance(layout_domain_data, dict):
        layout_domain = (layout_domain_data['width'], layout_domain_data['height'])
    else:
        layout_domain = tuple(layout_domain_data)
    
    # 读取 SDF 和 PMSDF
    sdf_path = sample_dir / "sdf.npy"
    pmsdf_path = sample_dir / "pmsdf.npy"
    
    if not sdf_path.exists():
        raise FileNotFoundError(f"找不到 SDF 文件: {sdf_path}")
    if not pmsdf_path.exists():
        raise FileNotFoundError(f"找不到 PMSDF 文件: {pmsdf_path}")
    
    sdf = np.load(sdf_path)
    pmsdf = np.load(pmsdf_path)
    
    # 如果是3D数组（多通道），取第一个通道
    if sdf.ndim == 3:
        sdf = sdf[:, :, 0]
    if pmsdf.ndim == 3:
        pmsdf = pmsdf[:, :, 0]
    
    return sdf, pmsdf, layout_domain, sample_def


def analyze_difference(sdf, pmsdf):
    """分析差异统计信息"""
    diff = pmsdf - sdf
    
    stats = {
        'mean_diff': np.mean(diff),
        'std_diff': np.std(diff),
        'min_diff': np.min(diff),
        'max_diff': np.max(diff),
        'abs_mean_diff': np.mean(np.abs(diff)),
        'abs_max_diff': np.max(np.abs(diff)),
        'relative_diff': np.mean(np.abs(diff)) / (np.abs(sdf).mean() + 1e-10)
    }
    
    # 分析内部和外部的差异
    inside_mask = sdf < 0  # 元件内部
    outside_mask = sdf > 0  # 元件外部
    
    if np.any(inside_mask):
        stats['inside_mean_diff'] = np.mean(diff[inside_mask])
        stats['inside_abs_mean_diff'] = np.mean(np.abs(diff[inside_mask]))
        stats['inside_max_diff'] = np.max(np.abs(diff[inside_mask]))
    
    if np.any(outside_mask):
        stats['outside_mean_diff'] = np.mean(diff[outside_mask])
        stats['outside_abs_mean_diff'] = np.mean(np.abs(diff[outside_mask]))
        stats['outside_max_diff'] = np.max(np.abs(diff[outside_mask]))
    
    return diff, stats


def visualize_comparison(sdf, pmsdf, diff, layout_domain, stats, save_path):
    """生成对比可视化图"""
    fig = plt.figure(figsize=(18, 12))
    
    extent = [0, layout_domain[0], 0, layout_domain[1]]
    
    # 1. 原始 SDF
    ax1 = plt.subplot(3, 3, 1)
    im1 = ax1.imshow(sdf, extent=extent, origin='lower', cmap='RdBu_r', aspect='equal')
    ax1.set_title('原始 SDF', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    plt.colorbar(im1, ax=ax1, label='SDF 值')
    
    # 2. PMSDF
    ax2 = plt.subplot(3, 3, 2)
    im2 = ax2.imshow(pmsdf, extent=extent, origin='lower', cmap='RdBu_r', aspect='equal')
    ax2.set_title('功率调制 SDF (PMSDF)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    plt.colorbar(im2, ax=ax2, label='PMSDF 值')
    
    # 3. 差异场
    ax3 = plt.subplot(3, 3, 3)
    im3 = ax3.imshow(diff, extent=extent, origin='lower', cmap='seismic', aspect='equal')
    ax3.set_title('差异场 (PMSDF - SDF)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    plt.colorbar(im3, ax=ax3, label='差异值')
    
    # 4. 绝对差异
    ax4 = plt.subplot(3, 3, 4)
    abs_diff = np.abs(diff)
    im4 = ax4.imshow(abs_diff, extent=extent, origin='lower', cmap='hot', aspect='equal')
    ax4.set_title('绝对差异 |PMSDF - SDF|', fontsize=14, fontweight='bold')
    ax4.set_xlabel('X (m)')
    ax4.set_ylabel('Y (m)')
    plt.colorbar(im4, ax=ax4, label='绝对差异')
    
    # 5. 差异分布直方图
    ax5 = plt.subplot(3, 3, 5)
    ax5.hist(diff.flatten(), bins=100, color='steelblue', alpha=0.7, edgecolor='black')
    ax5.axvline(0, color='red', linestyle='--', linewidth=2, label='零差异')
    ax5.set_xlabel('差异值')
    ax5.set_ylabel('像素数量')
    ax5.set_title('差异分布直方图', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. 内部vs外部差异
    ax6 = plt.subplot(3, 3, 6)
    inside_mask = sdf < 0
    outside_mask = sdf > 0
    
    inside_diff = diff[inside_mask]
    outside_diff = diff[outside_mask]
    
    ax6.hist(inside_diff, bins=50, alpha=0.6, label='元件内部', color='red', edgecolor='black')
    ax6.hist(outside_diff, bins=50, alpha=0.6, label='元件外部', color='blue', edgecolor='black')
    ax6.axvline(0, color='black', linestyle='--', linewidth=2)
    ax6.set_xlabel('差异值')
    ax6.set_ylabel('像素数量')
    ax6.set_title('内部vs外部差异', fontsize=14, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. 统计信息文本
    ax7 = plt.subplot(3, 3, 7)
    ax7.axis('off')
    
    stats_text = f"""
    全局统计：
    ━━━━━━━━━━━━━━━━━━━━
    平均差异: {stats['mean_diff']:.6f}
    标准差: {stats['std_diff']:.6f}
    最小差异: {stats['min_diff']:.6f}
    最大差异: {stats['max_diff']:.6f}
    
    平均绝对差异: {stats['abs_mean_diff']:.6f}
    最大绝对差异: {stats['abs_max_diff']:.6f}
    相对差异: {stats['relative_diff']*100:.2f}%
    """
    
    if 'inside_mean_diff' in stats:
        stats_text += f"""
    内部统计（元件区域）：
    ━━━━━━━━━━━━━━━━━━━━
    平均差异: {stats['inside_mean_diff']:.6f}
    平均绝对差异: {stats['inside_abs_mean_diff']:.6f}
    最大绝对差异: {stats['inside_max_diff']:.6f}
    """
    
    if 'outside_mean_diff' in stats:
        stats_text += f"""
    外部统计（非元件区域）：
    ━━━━━━━━━━━━━━━━━━━━
    平均差异: {stats['outside_mean_diff']:.6f}
    平均绝对差异: {stats['outside_abs_mean_diff']:.6f}
    最大绝对差异: {stats['outside_max_diff']:.6f}
    """
    
    ax7.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
             fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 8. SDF 沿x轴剖面
    ax8 = plt.subplot(3, 3, 8)
    mid_y = sdf.shape[1] // 2
    x_coords = np.linspace(0, layout_domain[0], sdf.shape[0])
    
    ax8.plot(x_coords, sdf[:, mid_y], 'b-', linewidth=2, label='SDF', alpha=0.7)
    ax8.plot(x_coords, pmsdf[:, mid_y], 'r-', linewidth=2, label='PMSDF', alpha=0.7)
    ax8.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax8.set_xlabel('X (m)')
    ax8.set_ylabel('值')
    ax8.set_title(f'中心线剖面 (y={mid_y})', fontsize=14, fontweight='bold')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. 差异沿x轴剖面
    ax9 = plt.subplot(3, 3, 9)
    ax9.plot(x_coords, diff[:, mid_y], 'g-', linewidth=2, alpha=0.7)
    ax9.axhline(0, color='red', linestyle='--', linewidth=2, label='零差异')
    ax9.fill_between(x_coords, 0, diff[:, mid_y], alpha=0.3, color='green')
    ax9.set_xlabel('X (m)')
    ax9.set_ylabel('差异值')
    ax9.set_title(f'差异剖面 (y={mid_y})', fontsize=14, fontweight='bold')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ 对比分析图已保存: {save_path}")


def print_statistics(sample_name, stats):
    """打印统计信息"""
    print(f"\n{'='*60}")
    print(f"样本: {sample_name}")
    print(f"{'='*60}")
    print(f"\n全局统计：")
    print(f"  平均差异:         {stats['mean_diff']:>12.6f}")
    print(f"  标准差:           {stats['std_diff']:>12.6f}")
    print(f"  差异范围:         [{stats['min_diff']:.6f}, {stats['max_diff']:.6f}]")
    print(f"  平均绝对差异:     {stats['abs_mean_diff']:>12.6f}")
    print(f"  最大绝对差异:     {stats['abs_max_diff']:>12.6f}")
    print(f"  相对差异:         {stats['relative_diff']*100:>11.2f}%")
    
    if 'inside_mean_diff' in stats:
        print(f"\n元件内部统计：")
        print(f"  平均差异:         {stats['inside_mean_diff']:>12.6f}")
        print(f"  平均绝对差异:     {stats['inside_abs_mean_diff']:>12.6f}")
        print(f"  最大绝对差异:     {stats['inside_max_diff']:>12.6f}")
    
    if 'outside_mean_diff' in stats:
        print(f"\n元件外部统计：")
        print(f"  平均差异:         {stats['outside_mean_diff']:>12.6f}")
        print(f"  平均绝对差异:     {stats['outside_abs_mean_diff']:>12.6f}")
        print(f"  最大绝对差异:     {stats['outside_max_diff']:>12.6f}")


def main():
    parser = argparse.ArgumentParser(description='比较 SDF 与 PMSDF 的差异')
    parser.add_argument('path', help='样本目录路径或包含多个样本的根目录')
    parser.add_argument('--all', action='store_true', 
                       help='处理所有样本（当path为包含多个sample_*的目录时）')
    parser.add_argument('--output', '-o', 
                       help='输出目录（默认保存在样本目录）')
    
    args = parser.parse_args()
    
    path = Path(args.path)
    
    if not path.exists():
        print(f"✗ 路径不存在: {path}")
        return 1
    
    # 判断是单个样本还是多个样本目录
    if path.is_dir() and (path / "sample_definition.json").exists():
        # 单个样本
        sample_dirs = [path]
    elif args.all:
        # 多个样本
        sample_dirs = sorted([d for d in path.glob("sample_*") if d.is_dir()])
        if not sample_dirs:
            print(f"✗ 在 {path} 下找不到样本目录")
            return 1
    else:
        print("请指定单个样本目录，或使用 --all 处理多个样本")
        return 1
    
    print(f"找到 {len(sample_dirs)} 个样本")
    
    for sample_dir in sample_dirs:
        try:
            print(f"\n处理样本: {sample_dir.name}")
            
            # 加载数据
            sdf, pmsdf, layout_domain, sample_def = load_sample_data(sample_dir)
            print(f"  ✓ 数据加载完成")
            print(f"    SDF 形状: {sdf.shape}")
            print(f"    PMSDF 形状: {pmsdf.shape}")
            print(f"    布局域: {layout_domain}")
            
            # 分析差异
            diff, stats = analyze_difference(sdf, pmsdf)
            
            # 打印统计
            print_statistics(sample_dir.name, stats)
            
            # 生成可视化
            output_dir = Path(args.output) if args.output else sample_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            save_path = output_dir / "sdf_pmsdf_comparison.png"
            
            visualize_comparison(sdf, pmsdf, diff, layout_domain, stats, save_path)
            
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*60}")
    print("分析完成！")
    print(f"{'='*60}")
    
    return 0


if __name__ == "__main__":
    exit(main())


