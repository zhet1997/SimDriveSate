#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
G-U-T 格式数据集加载脚本

用于加载 G-U-T 格式的 h5 文件，支持训练/验证集划分、数据打乱等功能。

使用示例:
    from load_gut_dataset import load_gut_dataset
    
    train_G, train_U, train_T, valid_G, valid_U, valid_T = load_gut_dataset(
        h5_path='./packaged_data/heat_dataset.h5',
        train_num=1600,
        valid_num=400,
        shuffled=True
    )
"""

import os
import h5py
import numpy as np


def load_gut_dataset(
    h5_path=None,
    train_num=None,
    valid_num=None,
    shuffled=False,
    num_u_channels=None
):
    """
    加载 G-U-T 格式的数据集
    
    Args:
        h5_path: h5 文件路径，默认使用最新打包的数据集
        train_num: 训练集样本数，默认使用 80%
        valid_num: 验证集样本数，默认使用 20%
        shuffled: 是否打乱数据（使用固定 seed=8905 保证可复现）
        num_u_channels: 验证 U 数据的通道数（None=不验证）
    
    Returns:
        train_G: (train_num, H, W, 4) - 训练集 G 数据
        train_U: (train_num, H, W, k) - 训练集 U 数据
        train_T: (train_num, H, W, 1) - 训练集 T 数据
        valid_G: (valid_num, H, W, 4) - 验证集 G 数据（如果 valid_num > 0）
        valid_U: (valid_num, H, W, k) - 验证集 U 数据
        valid_T: (valid_num, H, W, 1) - 验证集 T 数据
    """
    # 设置默认路径
    if h5_path is None:
        h5_path = "./packaged_data_20251216/heat_dataset.h5"
    
    # 检查文件是否存在
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"H5文件不存在: {h5_path}")
    
    # 加载数据
    with h5py.File(h5_path, 'r') as f:
        G = f['G'][:]  # (N, H, W, 4)
        U = f['U'][:]  # (N, H, W, k)
        T = f['T'][:]  # (N, H, W, 1)
        total_samples = G.shape[0]
        
        print(f"数据集信息:")
        print(f"  总样本数: {total_samples}")
        print(f"  G 数据: {G.shape} - [cooling_sdf, cooling_temp, coord_x, coord_y]")
        print(f"  U 数据: {U.shape} - [pmsdf {U.shape[3]} 通道]")
        print(f"  T 数据: {T.shape} - [temperature]")
    
    # 验证 U 通道数（如果指定）
    if num_u_channels is not None:
        actual_channels = U.shape[3]
        if actual_channels != num_u_channels:
            raise ValueError(
                f"U通道数不匹配: 期望 {num_u_channels} 个通道，实际 {actual_channels} 个通道"
            )
        print(f"  ✓ U通道数验证通过: {num_u_channels}")
    
    # 设置默认样本数
    if train_num is None:
        train_num = int(total_samples * 0.8)
    if valid_num is None:
        valid_num = total_samples - train_num
    
    # 校验样本数
    if train_num + valid_num > total_samples:
        raise ValueError(
            f"样本数超出范围: train_num({train_num}) + valid_num({valid_num}) > total_samples({total_samples})"
        )
    
    # 如果需要打乱数据
    if shuffled:
        np.random.seed(8905)
        idx = np.random.permutation(total_samples)
        G, U, T = G[idx], U[idx], T[idx]
        print(f"  数据已打乱（seed=8905）")
    
    # 划分数据集
    train_G = G[:train_num]
    train_U = U[:train_num]
    train_T = T[:train_num]
    
    valid_G = G[-valid_num:] if valid_num > 0 else None
    valid_U = U[-valid_num:] if valid_num > 0 else None
    valid_T = T[-valid_num:] if valid_num > 0 else None
    
    print(f"\n数据划分:")
    print(f"  训练集: {train_num} 个样本")
    if valid_num > 0:
        print(f"  验证集: {valid_num} 个样本")
    else:
        print(f"  验证集: 无")
    
    return train_G, train_U, train_T, valid_G, valid_U, valid_T


def load_gut_as_inputs_outputs(h5_path=None, **kwargs):
    """
    将 G 和 U 合并为 inputs 返回（兼容旧代码格式）
    
    Args:
        h5_path: h5 文件路径
        **kwargs: 传递给 load_gut_dataset 的其他参数
    
    Returns:
        train_inputs: (train_num, H, W, 4+k) - 训练集输入（G+U合并）
        train_outputs: (train_num, H, W, 1) - 训练集输出（T）
        valid_inputs: (valid_num, H, W, 4+k) - 验证集输入
        valid_outputs: (valid_num, H, W, 1) - 验证集输出
    """
    train_G, train_U, train_T, valid_G, valid_U, valid_T = load_gut_dataset(h5_path, **kwargs)
    
    # 将 G 和 U 沿最后一个轴合并
    train_inputs = np.concatenate([train_G, train_U], axis=-1)
    train_outputs = train_T
    
    valid_inputs = np.concatenate([valid_G, valid_U], axis=-1) if valid_G is not None else None
    valid_outputs = valid_T
    
    return train_inputs, train_outputs, valid_inputs, valid_outputs


def main():
    """测试加载函数的不同使用场景"""
    # 固定使用的数据集路径
    H5_PATH = './packaged_data_20251216/heat_dataset.h5'
    
    print("=" * 70)
    print("测试 1: 加载全部数据（默认 80/20 划分）")
    print("=" * 70)
    train_G, train_U, train_T, valid_G, valid_U, valid_T = load_gut_dataset(
        h5_path=H5_PATH
    )
    print(f"\n结果:")
    print(f"  train_G: {train_G.shape}")
    print(f"  train_U: {train_U.shape}")
    print(f"  train_T: {train_T.shape}")
    print(f"  valid_G: {valid_G.shape if valid_G is not None else None}")
    print(f"  valid_U: {valid_U.shape if valid_U is not None else None}")
    print(f"  valid_T: {valid_T.shape if valid_T is not None else None}")
    
    print("\n" + "=" * 70)
    print("测试 2: 指定训练/验证集大小")
    print("=" * 70)
    train_G, train_U, train_T, valid_G, valid_U, valid_T = load_gut_dataset(
        h5_path=H5_PATH,
        train_num=1,
        valid_num=1
    )
    print(f"\n结果:")
    print(f"  train_G: {train_G.shape}")
    print(f"  valid_G: {valid_G.shape if valid_G is not None else None}")
    
    print("\n" + "=" * 70)
    print("测试 3: 打乱数据（固定seed）")
    print("=" * 70)
    train_G, train_U, train_T, valid_G, valid_U, valid_T = load_gut_dataset(
        h5_path=H5_PATH,
        train_num=1,
        valid_num=1,
        shuffled=True
    )
    print(f"\n结果:")
    print(f"  train_G: {train_G.shape}")
    print(f"  第一个样本 G 数据范围: [{train_G[0].min():.3f}, {train_G[0].max():.3f}]")
    
    print("\n" + "=" * 70)
    print("测试 4: 验证U通道数")
    print("=" * 70)
    train_G, train_U, train_T, valid_G, valid_U, valid_T = load_gut_dataset(
        h5_path=H5_PATH,
        num_u_channels=12  # 验证是否为12通道
    )
    print(f"\n结果:")
    print(f"  U通道数验证成功: {train_U.shape[3]} 通道")
    
    print("\n" + "=" * 70)
    print("测试 5: 使用便捷函数（兼容旧格式）")
    print("=" * 70)
    train_inputs, train_outputs, valid_inputs, valid_outputs = load_gut_as_inputs_outputs(
        h5_path=H5_PATH,
        train_num=1,
        valid_num=1
    )
    print(f"\n结果:")
    print(f"  train_inputs (G+U合并): {train_inputs.shape}")
    print(f"  train_outputs (T): {train_outputs.shape}")
    print(f"  通道组成: G(4) + U(12) = {train_inputs.shape[3]} 通道")
    
    print("\n" + "=" * 70)
    print("✅ 所有测试完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()

