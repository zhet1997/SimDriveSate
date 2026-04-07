#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集打包功能使用示例

演示如何使用新增的后处理和打包功能
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simdrivesate.utils import (
    preprocess_sample_data,
    batch_preprocess_samples,
    get_existing_sample_ids,
    analyze_boundary_temperatures,
    collect_and_package_dataset,
    load_h5_dataset
)


def example_1_preprocess_single_sample():
    """示例1：预处理单个样本"""
    print("=" * 60)
    print("示例1：预处理单个样本")
    print("=" * 60)
    
    # 假设样本目录
    sample_dir = Path("./heat_dataset/samples/sample_0001")
    
    if not sample_dir.exists():
        print(f"样本目录不存在: {sample_dir}")
        return
    
    # 预处理样本
    success, message, generated_data = preprocess_sample_data(
        sample_dir,
        generate_sdf=True,       # 生成cooling_sdf
        generate_coords=True,    # 生成坐标网格
        grid_size=(256, 256),
        coord_origin="center"
    )
    
    if success:
        print(f"✓ 预处理成功: {message}")
        print(f"  生成的文件:")
        for key, filepath in generated_data.items():
            print(f"    - {key}: {filepath}")
    else:
        print(f"✗ 预处理失败: {message}")
    
    print()


def example_2_batch_preprocess():
    """示例2：批量预处理所有样本"""
    print("=" * 60)
    print("示例2：批量预处理所有样本")
    print("=" * 60)
    
    root_dir = Path("./heat_dataset/samples")
    
    if not root_dir.exists():
        print(f"数据集目录不存在: {root_dir}")
        return
    
    # 批量预处理
    stats = batch_preprocess_samples(
        root_dir=root_dir,
        sample_pattern="sample_*",
        generate_sdf=True,
        generate_coords=True
    )
    
    print(f"✓ 批量预处理完成")
    print(f"  总样本数: {stats['total']}")
    print(f"  成功: {stats['success']}")
    print(f"  失败: {stats['failed']}")
    
    if stats['failed'] > 0:
        print(f"  失败样本:")
        for failed in stats['failed_samples'][:5]:  # 仅显示前5个
            print(f"    - {failed['sample_id']}: {failed['reason']}")
    
    print()


def example_3_analyze_temperatures():
    """示例3：分析边界温度分布"""
    print("=" * 60)
    print("示例3：分析边界温度分布")
    print("=" * 60)
    
    root_dir = Path("./heat_dataset/samples")
    
    if not root_dir.exists():
        print(f"数据集目录不存在: {root_dir}")
        return
    
    # 获取样本ID
    sample_ids = get_existing_sample_ids(root_dir)
    print(f"发现 {len(sample_ids)} 个样本")
    
    # 分析温度分布
    temperatures, valid_samples = analyze_boundary_temperatures(root_dir, sample_ids)
    
    if len(temperatures) > 0:
        print(f"✓ 边界温度统计:")
        print(f"  有效样本: {len(valid_samples)}")
        print(f"  温度范围: [{temperatures.min():.2f}, {temperatures.max():.2f}] K")
        print(f"  平均值: {temperatures.mean():.2f} K")
        print(f"  标准差: {temperatures.std():.2f} K")
    
    print()


def example_4_package_dataset():
    """示例4：打包数据集为H5和MAT格式"""
    print("=" * 60)
    print("示例4：打包数据集")
    print("=" * 60)
    
    root_dir = Path("./heat_dataset/samples")
    output_dir = Path("./packaged_data")
    
    if not root_dir.exists():
        print(f"数据集目录不存在: {root_dir}")
        return
    
    # 打包数据集
    stats = collect_and_package_dataset(
        root_dir=root_dir,
        output_dir=output_dir,
        dataset_name="heat_dataset_example",
        validate_samples=True,
        save_h5=True,
        save_mat=True,
        use_uniform_cooling_temp=True  # 使用统一边界温度（推荐）
    )
    
    print(f"✓ 打包完成")
    print(f"  总样本数: {stats['total_samples']}")
    print(f"  有效样本: {stats['valid_samples']}")
    print(f"  成功保存: {stats['successful_saves']}")
    
    if stats['invalid_samples'] > 0:
        print(f"  无效样本: {stats['invalid_samples']}")
    
    print(f"  输出文件:")
    for output_file in stats['output_files']:
        print(f"    - {output_file}")
    
    print()


def example_5_load_dataset():
    """示例5：加载已打包的数据集"""
    print("=" * 60)
    print("示例5：加载已打包的数据集")
    print("=" * 60)
    
    h5_file = Path("./packaged_data/heat_dataset_example.h5")
    
    if not h5_file.exists():
        print(f"数据集文件不存在: {h5_file}")
        print("请先运行示例4生成数据集")
        return
    
    # 加载数据集
    dataset = load_h5_dataset(h5_file, load_metadata=True)
    
    print(f"✓ 数据集加载成功")
    print(f"  样本数: {len(dataset['sample_ids'])}")
    print(f"  输入形状: {dataset['inputs'].shape}")
    print(f"  输出形状: {dataset['outputs'].shape}")
    
    if 'metadata' in dataset:
        print(f"  元数据:")
        for key, value in list(dataset['metadata'].items())[:10]:
            print(f"    - {key}: {value}")
    
    # 示例：访问数据
    print(f"\n  第一个样本:")
    print(f"    - Sample ID: {dataset['sample_ids'][0]}")
    print(f"    - 输入形状: {dataset['inputs'][0].shape}")
    print(f"    - 输出形状: {dataset['outputs'][0].shape}")
    
    if 'boundary_temperatures' in dataset:
        print(f"    - 边界温度: {dataset['boundary_temperatures'][0]:.2f} K")
    
    print()


def example_6_custom_channels():
    """示例6：自定义输入输出通道"""
    print("=" * 60)
    print("示例6：自定义输入输出通道")
    print("=" * 60)
    
    from simdrivesate.utils import process_single_sample_for_ml
    
    sample_dir = Path("./heat_dataset/samples/sample_0001")
    
    if not sample_dir.exists():
        print(f"样本目录不存在: {sample_dir}")
        return
    
    # 自定义通道配置
    input_channels = [
        'component_power',   # 仅使用功率
        'cooling_sdf',       # 和散热窗SDF
        'coord_x',
        'coord_y'
    ]
    
    output_channels = ['temperature']
    
    inputs, outputs, success, message = process_single_sample_for_ml(
        sample_dir,
        input_channels=input_channels,
        output_channels=output_channels,
        use_uniform_cooling_temp=True
    )
    
    if success:
        print(f"✓ 自定义通道处理成功")
        print(f"  输入形状: {inputs.shape}")
        print(f"  输出形状: {outputs.shape}")
        print(f"  通道数: {inputs.shape[-1]}")
    else:
        print(f"✗ 处理失败: {message}")
    
    print()


def main():
    """运行所有示例"""
    print("\n数据集打包功能示例\n")
    
    examples = [
        ("预处理单个样本", example_1_preprocess_single_sample),
        ("批量预处理", example_2_batch_preprocess),
        ("分析边界温度", example_3_analyze_temperatures),
        ("打包数据集", example_4_package_dataset),
        ("加载数据集", example_5_load_dataset),
        ("自定义通道", example_6_custom_channels),
    ]
    
    print("可用示例:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    
    print("\n运行所有示例...")
    print()
    
    for name, example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"✗ 示例 '{name}' 执行失败: {str(e)}")
            print()
    
    print("=" * 60)
    print("所有示例执行完成")
    print("=" * 60)


if __name__ == "__main__":
    main()

