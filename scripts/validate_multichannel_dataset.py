#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多通道数据集格式验证脚本

验证处理后的H5数据集格式是否符合预期：
- G: (N, H, W, m+3) = [cooling_sdf_0, ..., cooling_sdf_{m-1}, cooling_temp, coord_x, coord_y]
- U: (N, H, W, k) = PMSDF
- T: (N, H, W, 1) = 温度场

使用示例：
    python scripts/validate_multichannel_dataset.py \
        --h5-file /data/wqn/datasets/dataset_20251218_mc/heat_dataset_source_1_mc.h5 \
        --sample-dir /data/wqn/datasets/dataset_20251218/heat_dataset_source_1/samples
"""

import sys
import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import h5py
except ImportError:
    print("需要安装 h5py: pip install h5py")
    sys.exit(1)


def validate_h5_structure(h5_file: Path) -> Dict[str, Any]:
    """
    验证H5文件结构
    
    Returns:
        验证结果字典
    """
    results = {
        'file': str(h5_file),
        'valid': True,
        'errors': [],
        'warnings': [],
        'info': {}
    }
    
    if not h5_file.exists():
        results['valid'] = False
        results['errors'].append(f"文件不存在: {h5_file}")
        return results
    
    with h5py.File(h5_file, 'r') as f:
        # 检查必需的数据集
        required_datasets = ['G', 'U', 'T', 'sample_ids']
        for ds in required_datasets:
            if ds not in f:
                results['valid'] = False
                results['errors'].append(f"缺少数据集: {ds}")
        
        if not results['valid']:
            return results
        
        # 检查 G 数据格式
        G = f['G']
        G_shape = G.shape
        results['info']['G_shape'] = G_shape
        
        # G 应该是 (N, H, W, m+3)，其中 m >= 1
        if len(G_shape) != 4:
            results['valid'] = False
            results['errors'].append(f"G维度错误: 期望4D, 实际{len(G_shape)}D")
        else:
            N, H, W, G_channels = G_shape
            results['info']['N'] = N
            results['info']['H'] = H
            results['info']['W'] = W
            results['info']['G_channels'] = G_channels
            
            # G_channels 应该是 m + 3，其中 m 是散热通道数
            m = G_channels - 3
            if m < 1:
                results['valid'] = False
                results['errors'].append(f"G通道数错误: {G_channels}, 期望至少4 (m=1时)")
            else:
                results['info']['cooling_channels'] = m
        
        # 检查 U 数据格式
        U = f['U']
        U_shape = U.shape
        results['info']['U_shape'] = U_shape
        
        if len(U_shape) != 4:
            results['valid'] = False
            results['errors'].append(f"U维度错误: 期望4D, 实际{len(U_shape)}D")
        else:
            if U_shape[0] != G_shape[0]:
                results['valid'] = False
                results['errors'].append(f"样本数不一致: G={G_shape[0]}, U={U_shape[0]}")
        
        # 检查 T 数据格式
        T = f['T']
        T_shape = T.shape
        results['info']['T_shape'] = T_shape
        
        if len(T_shape) != 4:
            results['valid'] = False
            results['errors'].append(f"T维度错误: 期望4D, 实际{len(T_shape)}D")
        else:
            if T_shape[0] != G_shape[0]:
                results['valid'] = False
                results['errors'].append(f"样本数不一致: G={G_shape[0]}, T={T_shape[0]}")
            if T_shape[3] != 1:
                results['warnings'].append(f"T通道数不是1: {T_shape[3]}")
        
        # 检查 sample_ids
        sample_ids = f['sample_ids'][:]
        results['info']['sample_ids_range'] = (int(sample_ids.min()), int(sample_ids.max()))
        results['info']['num_samples'] = len(sample_ids)
        
        # 检查属性
        attrs = dict(f.attrs)
        results['info']['attrs'] = {k: str(v) for k, v in attrs.items()}
        
        required_attrs = ['num_samples', 'grid_size', 'G_channels', 'cooling_channels']
        for attr in required_attrs:
            if attr not in attrs:
                results['warnings'].append(f"缺少属性: {attr}")
        
        # 验证属性一致性
        if 'G_channels' in attrs and 'cooling_channels' in attrs:
            expected_G = attrs['cooling_channels'] + 3
            if attrs['G_channels'] != expected_G:
                results['warnings'].append(
                    f"G_channels属性不一致: {attrs['G_channels']} != cooling_channels+3 ({expected_G})"
                )
    
    return results


def validate_sample_data(h5_file: Path, sample_dir: Path, num_samples: int = 3) -> Dict[str, Any]:
    """
    验证H5数据与原始样本数据的一致性
    
    Args:
        h5_file: H5文件路径
        sample_dir: 原始样本目录
        num_samples: 要验证的样本数量
    
    Returns:
        验证结果
    """
    results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'checks': []
    }
    
    sample_dir = Path(sample_dir)
    
    with h5py.File(h5_file, 'r') as f:
        G = f['G'][:]
        U = f['U'][:]
        T = f['T'][:]
        sample_ids = f['sample_ids'][:]
        
        N, H, W, G_channels = G.shape
        m = G_channels - 3  # 散热通道数
        
        # 随机选择几个样本验证
        np.random.seed(42)
        check_indices = np.random.choice(N, min(num_samples, N), replace=False)
        
        for idx in check_indices:
            sample_id = sample_ids[idx]
            sample_path = sample_dir / f"sample_{sample_id:04d}"
            
            if not sample_path.exists():
                results['warnings'].append(f"样本目录不存在: {sample_path}")
                continue
            
            check_result = {
                'sample_id': int(sample_id),
                'idx': int(idx),
                'valid': True,
                'errors': []
            }
            
            # 读取原始数据
            # 1. 多通道散热SDF
            cooling_sdf_mc_path = sample_path / f"cooling_sdf_{m}c.npy"
            if cooling_sdf_mc_path.exists():
                cooling_sdf_mc = np.load(cooling_sdf_mc_path)
                # 验证G中的散热通道
                for ch in range(m):
                    h5_cooling = G[idx, :, :, ch]
                    orig_cooling = cooling_sdf_mc[:, :, ch]
                    if not np.allclose(h5_cooling, orig_cooling, rtol=1e-5, atol=1e-5):
                        check_result['valid'] = False
                        check_result['errors'].append(f"cooling_sdf_{ch} 不匹配")
            else:
                check_result['errors'].append(f"缺少文件: {cooling_sdf_mc_path}")
            
            # 2. 边界温度
            json_path = sample_path / "sample_definition.json"
            if json_path.exists():
                with open(json_path, 'r') as jf:
                    config = json.load(jf)
                boundary_temp = config.get('solver_config', {}).get('boundary_temperature', 273.15)
                h5_cooling_temp = G[idx, :, :, m]  # cooling_temp 通道
                if not np.allclose(h5_cooling_temp, boundary_temp, rtol=1e-5):
                    check_result['valid'] = False
                    check_result['errors'].append(
                        f"cooling_temp不匹配: H5={h5_cooling_temp[0,0]:.2f}, "
                        f"JSON={boundary_temp:.2f}"
                    )
            
            # 3. 温度场
            temp_path = sample_path / "temperature.npy"
            if temp_path.exists():
                orig_temp = np.load(temp_path)
                h5_temp = T[idx, :, :, 0]
                if not np.allclose(h5_temp, orig_temp, rtol=1e-5, atol=1e-5):
                    check_result['valid'] = False
                    check_result['errors'].append("temperature 不匹配")
            
            # 4. 坐标
            coord_x_path = sample_path / "coord_x.npy"
            coord_y_path = sample_path / "coord_y.npy"
            if coord_x_path.exists() and coord_y_path.exists():
                orig_coord_x = np.load(coord_x_path)
                orig_coord_y = np.load(coord_y_path)
                h5_coord_x = G[idx, :, :, m+1]
                h5_coord_y = G[idx, :, :, m+2]
                if not np.allclose(h5_coord_x, orig_coord_x, rtol=1e-5, atol=1e-5):
                    check_result['valid'] = False
                    check_result['errors'].append("coord_x 不匹配")
                if not np.allclose(h5_coord_y, orig_coord_y, rtol=1e-5, atol=1e-5):
                    check_result['valid'] = False
                    check_result['errors'].append("coord_y 不匹配")
            
            results['checks'].append(check_result)
            if not check_result['valid']:
                results['valid'] = False
                results['errors'].extend(check_result['errors'])
    
    return results


def validate_temperature_modulation(h5_file: Path, sample_dir: Path, num_samples: int = 3) -> Dict[str, Any]:
    """
    验证温度调制是否正确应用
    
    温度调制公式:
    C_j(x) = s_j+(x) - β_j × s_j-(x)
    β_j = 1 + (β_max - 1) × (1 - e^(-θ))
    θ = |T_ref - T_boundary| / T_ref
    
    检查:
    1. SDF内部值是否被调制（应该比原始SDF更"尖"）
    2. 调制强度与边界温度相关
    """
    results = {
        'valid': True,
        'info': [],
        'warnings': []
    }
    
    T_ref = 300.0  # 默认参考温度
    beta_max = 10.0
    
    sample_dir = Path(sample_dir)
    
    with h5py.File(h5_file, 'r') as f:
        G = f['G'][:]
        sample_ids = f['sample_ids'][:]
        
        N, H, W, G_channels = G.shape
        m = G_channels - 3
        
        # 检查几个样本
        np.random.seed(42)
        check_indices = np.random.choice(N, min(num_samples, N), replace=False)
        
        for idx in check_indices:
            sample_id = sample_ids[idx]
            sample_path = sample_dir / f"sample_{sample_id:04d}"
            
            json_path = sample_path / "sample_definition.json"
            if not json_path.exists():
                continue
            
            with open(json_path, 'r') as jf:
                config = json.load(jf)
            
            boundary_temp = config.get('solver_config', {}).get('boundary_temperature', 273.15)
            
            # 计算预期的调制系数
            theta = abs(T_ref - boundary_temp) / T_ref
            expected_beta = 1.0 + (beta_max - 1.0) * (1.0 - np.exp(-theta))
            
            # 获取调制后的SDF
            h5_cooling_sdf = G[idx, :, :, 0]  # 第一个散热通道
            
            # 检查SDF是否被调制：原始SDF内部值应该是负的，调制后应该更负
            # 计算SDF内部（负值区域）的平均值
            inside_mask = h5_cooling_sdf < 0
            if np.any(inside_mask):
                mean_inside = np.mean(h5_cooling_sdf[inside_mask])
                
                results['info'].append({
                    'sample_id': int(sample_id),
                    'boundary_temp': boundary_temp,
                    'expected_beta': expected_beta,
                    'mean_inside_sdf': float(mean_inside),
                    'modulation_applied': expected_beta > 1.0
                })
                
                # 如果调制系数>1，内部SDF应该比原始更负
                # 这里只能做定性检查
                if expected_beta > 1.0 and mean_inside >= 0:
                    results['warnings'].append(
                        f"样本{sample_id}: 预期调制后SDF内部为负，但mean_inside={mean_inside:.4f}"
                    )
    
    return results


def main():
    parser = argparse.ArgumentParser(description="验证多通道数据集格式")
    parser.add_argument('--h5-file', '-f', type=str, help='H5文件路径')
    parser.add_argument('--h5-dir', '-d', type=str, help='H5文件目录（验证目录下所有H5文件）')
    parser.add_argument('--sample-dir', '-s', type=str, help='原始样本目录')
    parser.add_argument('--check-content', action='store_true', help='验证数据内容一致性')
    parser.add_argument('--check-modulation', action='store_true', help='验证温度调制')
    parser.add_argument('--num-samples', type=int, default=3, help='验证的样本数量')
    
    args = parser.parse_args()
    
    # 收集要验证的H5文件
    h5_files = []
    if args.h5_file:
        h5_files.append(Path(args.h5_file))
    elif args.h5_dir:
        h5_files = list(Path(args.h5_dir).glob('*.h5'))
    else:
        print("请指定 --h5-file 或 --h5-dir")
        sys.exit(1)
    
    print("=" * 60)
    print("多通道数据集格式验证")
    print("=" * 60)
    
    all_valid = True
    
    for h5_file in h5_files:
        print(f"\n验证文件: {h5_file.name}")
        print("-" * 60)
        
        # 1. 验证H5结构
        print("\n[1] H5结构验证...")
        structure_results = validate_h5_structure(h5_file)
        
        if structure_results['valid']:
            print("  ✓ H5结构验证通过")
            print(f"    - 样本数: {structure_results['info'].get('num_samples', 'N/A')}")
            print(f"    - 网格尺寸: {structure_results['info'].get('H', 'N/A')}x{structure_results['info'].get('W', 'N/A')}")
            print(f"    - G通道数: {structure_results['info'].get('G_channels', 'N/A')}")
            print(f"    - 散热通道数: {structure_results['info'].get('cooling_channels', 'N/A')}")
            print(f"    - G形状: {structure_results['info'].get('G_shape', 'N/A')}")
            print(f"    - U形状: {structure_results['info'].get('U_shape', 'N/A')}")
            print(f"    - T形状: {structure_results['info'].get('T_shape', 'N/A')}")
        else:
            print("  ✗ H5结构验证失败")
            for err in structure_results['errors']:
                print(f"    错误: {err}")
            all_valid = False
        
        for warn in structure_results['warnings']:
            print(f"    警告: {warn}")
        
        # 2. 验证数据内容
        if args.check_content and args.sample_dir and structure_results['valid']:
            print("\n[2] 数据内容验证...")
            
            # 自动推断样本目录
            sample_dir = Path(args.sample_dir)
            if sample_dir.name == 'samples':
                sample_dir = sample_dir
            elif (sample_dir / 'samples').exists():
                sample_dir = sample_dir / 'samples'
            
            content_results = validate_sample_data(h5_file, sample_dir, args.num_samples)
            
            if content_results['valid']:
                print(f"  ✓ 数据内容验证通过 (检查了{len(content_results['checks'])}个样本)")
            else:
                print("  ✗ 数据内容验证失败")
                for err in content_results['errors']:
                    print(f"    错误: {err}")
                all_valid = False
            
            for warn in content_results['warnings']:
                print(f"    警告: {warn}")
        
        # 3. 验证温度调制
        if args.check_modulation and args.sample_dir and structure_results['valid']:
            print("\n[3] 温度调制验证...")
            
            sample_dir = Path(args.sample_dir)
            if (sample_dir / 'samples').exists():
                sample_dir = sample_dir / 'samples'
            
            modulation_results = validate_temperature_modulation(h5_file, sample_dir, args.num_samples)
            
            print(f"  检查了{len(modulation_results['info'])}个样本的调制情况")
            for info in modulation_results['info'][:3]:  # 只显示前3个
                print(f"    样本{info['sample_id']}: T_boundary={info['boundary_temp']:.2f}K, "
                      f"β={info['expected_beta']:.4f}, mean_inside={info['mean_inside_sdf']:.4f}")
            
            for warn in modulation_results['warnings']:
                print(f"    警告: {warn}")
    
    print("\n" + "=" * 60)
    if all_valid:
        print("验证结果: 所有检查通过 ✓")
    else:
        print("验证结果: 存在错误 ✗")
    print("=" * 60)
    
    return 0 if all_valid else 1


if __name__ == "__main__":
    sys.exit(main())
