#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试G-U-T数据打包功能

用于验证重构后的打包功能是否正常工作
"""

import numpy as np
from pathlib import Path
from simdrivesate.utils import process_single_sample, load_h5_dataset

def test_single_sample_processing():
    """测试单个样本处理"""
    print("=" * 60)
    print("测试单个样本处理")
    print("=" * 60)
    
    # 假设你的数据集路径
    sample_dir = Path("./my_dataset_20251216/samples/sample_0000")
    
    if not sample_dir.exists():
        print(f"样本目录不存在: {sample_dir}")
        print("请修改sample_dir为实际的样本路径")
        return False
    
    # 处理样本
    G_data, U_data, T_data, success, message = process_single_sample(
        sample_dir, require_temperature=True
    )
    
    if not success:
        print(f"❌ 处理失败: {message}")
        return False
    
    print(f"✓ 处理成功")
    print(f"  G数据形状: {G_data.shape} (应为 H x W x 4)")
    print(f"  U数据形状: {U_data.shape} (应为 H x W x k)")
    print(f"  T数据形状: {T_data.shape if T_data is not None else 'None'} (应为 H x W x 1)")
    
    # 验证数据类型
    assert G_data.dtype == np.float32, "G数据类型应为float32"
    assert U_data.dtype == np.float32, "U数据类型应为float32"
    if T_data is not None:
        assert T_data.dtype == np.float32, "T数据类型应为float32"
    
    # 验证形状
    assert G_data.shape[2] == 4, "G数据应有4个通道"
    assert T_data is None or T_data.shape[2] == 1, "T数据应有1个通道"
    
    print("✓ 所有验证通过")
    return True


def test_h5_loading():
    """测试H5文件加载"""
    print("\n" + "=" * 60)
    print("测试H5文件加载")
    print("=" * 60)
    
    # 假设打包后的H5文件路径
    h5_file = Path("./packaged_data/heat_dataset.h5")
    
    if not h5_file.exists():
        print(f"H5文件不存在: {h5_file}")
        print("请先运行打包脚本生成H5文件")
        return False
    
    # 加载数据集
    dataset = load_h5_dataset(h5_file)
    
    print(f"✓ 加载成功")
    print(f"  样本数: {dataset['num_samples']}")
    print(f"  网格尺寸: {dataset['grid_size']}")
    print(f"  通道数: {dataset['channels']}")
    print(f"  G形状: {dataset['G'].shape}")
    print(f"  U形状: {dataset['U'].shape}")
    print(f"  T形状: {dataset['T'].shape if dataset['T'] is not None else 'None'}")
    
    # 验证数据结构
    N = dataset['num_samples']
    assert dataset['G'].shape[0] == N, "G数据样本数应匹配"
    assert dataset['U'].shape[0] == N, "U数据样本数应匹配"
    assert dataset['G'].shape[3] == 4, "G数据应有4个通道"
    
    # 测试索引访问
    sample_0_G = dataset['G'][0]
    sample_0_U = dataset['U'][0]
    print(f"\n✓ 第一个样本:")
    print(f"  G: {sample_0_G.shape}, 范围: [{sample_0_G.min():.2f}, {sample_0_G.max():.2f}]")
    print(f"  U: {sample_0_U.shape}, 范围: [{sample_0_U.min():.2f}, {sample_0_U.max():.2f}]")
    
    print("✓ 所有验证通过")
    return True


if __name__ == "__main__":
    print("开始测试G-U-T数据打包功能\n")
    
    # 测试1: 单个样本处理
    success1 = test_single_sample_processing()
    
    # 测试2: H5文件加载
    success2 = test_h5_loading()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("✅ 所有测试通过!")
    else:
        print("⚠️ 部分测试未通过，请检查上述信息")
    print("=" * 60)

