#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集打包脚本 - G-U-T格式

将已完成后处理的样本数据打包为H5格式，包含三个数据块：
- G数据 (N, H, W, 4): 通用全场参数 [cooling_sdf, cooling_temp, coord_x, coord_y]
- U数据 (N, H, W, k): 功率调制SDF [pmsdf的k个通道]
- T数据 (N, H, W, 1): 温度场输出

使用方法:

基本用法：
    python scripts/dataset_packaging_split.py --input_dir ./my_dataset/samples --output_dir ./packaged_data

完整参数示例：
    python scripts/dataset_packaging_split.py \\
        --input_dir ./my_dataset/samples \\
        --output_dir ./packaged_data \\
        --dataset_name heat_dataset \\
        --verbose

不要求温度场输出：
    python scripts/dataset_packaging_split.py \\
        --input_dir ./my_dataset/samples \\
        --output_dir ./packaged_data \\
        --no-temperature

参数说明：
    --input_dir: 输入样本目录（默认: ./my_dataset/samples）
    --output_dir: 输出目录（默认: ./packaged_data）
    --dataset_name: 数据集名称（默认: heat_dataset）
    --no-temperature: 不要求温度场输出
    --verbose, -v: 显示详细输出
"""

import argparse
import sys
import numpy as np
from pathlib import Path
from typing import List, Tuple
import logging

from simdrivesate.utils import (
    get_existing_sample_ids,
    collect_and_package_dataset,
    load_h5_dataset
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_pmsdf_consistency(input_dir: Path, sample_ids: List[int]) -> Tuple[int, bool, str]:
    """
    检查所有样本的PMSDF通道数是否一致
    
    Args:
        input_dir: 输入目录
        sample_ids: 样本ID列表
    
    Returns:
        Tuple: (k, consistent, message)
            - k: PMSDF通道数
            - consistent: 是否一致
            - message: 消息
    """
    channel_counts = []
    
    for sample_id in sample_ids:
        sample_dir = input_dir / f"sample_{sample_id:04d}"
        pmsdf_files = list(sample_dir.glob('pmsdf*.npy'))
        
        if not pmsdf_files:
            return 0, False, f"样本 {sample_id} 缺少PMSDF文件"
        
        # 选择PMSDF文件
        multi_channel = [f for f in pmsdf_files if '_' in f.stem]
        if multi_channel:
            pmsdf_file = multi_channel[0]
        else:
            pmsdf_file = sample_dir / 'pmsdf.npy'
        
        # 读取并检查通道数
        pmsdf_data = np.load(pmsdf_file)
        if pmsdf_data.ndim == 2:
            k = 1
        elif pmsdf_data.ndim == 3:
            k = pmsdf_data.shape[2]
        else:
            return 0, False, f"样本 {sample_id} PMSDF数据维度异常: {pmsdf_data.ndim}"
        
        channel_counts.append(k)
    
    # 检查一致性
    if len(set(channel_counts)) == 1:
        return channel_counts[0], True, f"所有样本PMSDF通道数一致: {channel_counts[0]}"
    else:
        return 0, False, f"PMSDF通道数不一致: {set(channel_counts)}"


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='数据集打包工具 (G-U-T格式)')
    parser.add_argument('--input_dir', type=str, default='./my_dataset/samples',
                       help='输入样本目录 (默认: ./my_dataset/samples)')
    parser.add_argument('--output_dir', type=str, default='./packaged_data',
                       help='输出目录 (默认: ./packaged_data)')
    parser.add_argument('--dataset_name', type=str, default='heat_dataset',
                       help='数据集名称 (默认: heat_dataset)')
    parser.add_argument('--no-temperature', action='store_true', default=False,
                       help='不要求温度场输出 (默认: False)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='显示详细输出')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # 检查输入目录
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        logger.error(f"输入目录不存在: {input_dir}")
        return 1
    
    # 检查是否有样本
    sample_dirs = [d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith('sample_')]
    if not sample_dirs:
        logger.error(f"在 {input_dir} 中未找到样本目录")
        return 1
    
    logger.info(f"发现 {len(sample_dirs)} 个样本目录")
    
    try:
        # 获取样本ID列表
        sample_ids = get_existing_sample_ids(input_dir)
        logger.info(f"样本ID范围: {min(sample_ids)} - {max(sample_ids)}")
        
        # 步骤1: 检查PMSDF通道一致性
        logger.info("检查PMSDF通道一致性...")
        k, consistent, msg = check_pmsdf_consistency(input_dir, sample_ids)
        
        if not consistent:
            logger.error(f"PMSDF通道数不一致: {msg}")
            return 1
        
        logger.info(f"PMSDF通道数: {k}")
        
        # 步骤2: 打包数据集为G-U-T格式
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        stats = collect_and_package_dataset(
            root_dir=input_dir,
            output_dir=output_dir,
            dataset_name=args.dataset_name,
            require_temperature=not args.no_temperature
        )
        
        logger.info(f"打包完成: {stats['h5_file']}")
        logger.info(f"  样本数: {stats['num_samples']}")
        logger.info(f"  网格尺寸: {stats['grid_size']}")
        logger.info(f"  通道数: G={stats['channels']['G']}, U={stats['channels']['U']}, T={stats['channels']['T']}")
        
        # 步骤3: 验证加载
        h5_file = Path(stats['h5_file'])
        if h5_file.exists():
            try:
                dataset = load_h5_dataset(h5_file)
                logger.info("数据集验证通过")
                
            except Exception as e:
                logger.error(f"数据集加载失败: {str(e)}")
                return 1
        
        logger.info("数据集打包完成!")
        return 0
        
    except Exception as e:
        logger.error(f"执行过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
