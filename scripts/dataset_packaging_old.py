#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集打包脚本

用于将已完成后处理的样本数据打包为H5格式，便于在其他项目中通过 import simdrivesate 使用。

执行步骤：
1. 分析边界温度分布和SDF通道信息
2. 打包数据集为H5格式
3. 加载检查验证数据集完整性

使用方法：

基本用法（使用默认参数）：
    python scripts/dataset_packaging.py --input_dir ./my_dataset/samples --output_dir ./packaged_data

完整参数示例：
    python scripts/dataset_packaging.py \\
        --input_dir ./my_dataset/samples \\
        --output_dir ./packaged_data \\
        --dataset_name heat_dataset \\
        --save_h5 \\
        --verbose

仅处理输入数据（不要求温度场输出）：
    python scripts/dataset_packaging.py \\
        --input_dir ./my_dataset/samples \\
        --output_dir ./packaged_data \\
        --inputs-only

参数说明：
    --input_dir: 输入样本目录（默认: ./my_dataset/samples）
    --output_dir: 输出目录（默认: ./packaged_data）
    --dataset_name: 数据集名称（默认: heat_dataset）
    --inputs-only: 仅处理输入数据，不要求温度场输出
    --save_h5: 是否保存H5格式（默认: True）
    --verbose, -v: 显示详细输出
"""

import argparse
import sys
from pathlib import Path
import logging

from simdrivesate.analysis import analyze_sdf_channels, analyze_boundary_temperatures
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



def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='数据集打包工具')
    parser.add_argument('--input_dir', type=str, default='./my_dataset/samples',
                       help='输入样本目录 (默认: ./my_dataset/samples)')
    parser.add_argument('--output_dir', type=str, default='./packaged_data',
                       help='输出目录 (默认: ./packaged_data)')
    parser.add_argument('--dataset_name', type=str, default='heat_dataset',
                       help='数据集名称 (默认: heat_dataset)')
    parser.add_argument('--inputs-only', action='store_true', default=False,
                       help='仅处理输入数据，不要求温度场输出 (默认: False)')
    parser.add_argument('--save_h5', action='store_true', default=True,
                       help='是否保存H5格式 (默认: True)')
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
        # 步骤1: 分析边界温度分布和SDF通道信息
        logger.info("=" * 60)
        logger.info("步骤1: 分析边界温度分布和SDF通道信息")
        logger.info("=" * 60)
        
        sample_ids = get_existing_sample_ids(input_dir)
        logger.info(f"发现 {len(sample_ids)} 个样本")
        
        # 分析SDF通道信息
        sdf_channel_info = analyze_sdf_channels(input_dir, sample_ids)
        if sdf_channel_info:
            logger.info(f"✓ SDF通道信息:")
            logger.info(f"  元件SDF通道数: {sdf_channel_info['component_sdf_channels']}")
            logger.info(f"  总输入通道数: {sdf_channel_info['total_input_channels']}")
            logger.info(f"  SDF文件模式: {sdf_channel_info['sdf_file_pattern']}")
        
        temperatures, valid_samples = analyze_boundary_temperatures(input_dir, sample_ids)
        
        if len(temperatures) > 0:
            logger.info(f"✓ 边界温度统计:")
            logger.info(f"  有效样本: {len(valid_samples)}")
            logger.info(f"  温度范围: [{temperatures.min():.2f}, {temperatures.max():.2f}] K")
            logger.info(f"  平均值: {temperatures.mean():.2f} K")
            logger.info(f"  标准差: {temperatures.std():.2f} K")
        else:
            logger.warning("未找到有效的边界温度数据")
        
        # 步骤2: 打包数据集
        logger.info("=" * 60)
        logger.info("步骤2: 打包数据集")
        logger.info("=" * 60)
        
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        stats = collect_and_package_dataset(
            root_dir=input_dir,
            output_dir=output_dir,
            dataset_name=args.dataset_name,
            require_outputs=not args.inputs_only,
            save_h5=args.save_h5,
        )
        
        logger.info(f"✓ 打包完成")
        logger.info(f"  总样本数: {stats['total_samples']}")
        logger.info(f"  有效样本: {stats['valid_samples']}")
        logger.info(f"  成功保存: {stats['successful_saves']}")
        
        if stats['invalid_samples'] > 0:
            logger.warning(f"  无效样本: {stats['invalid_samples']}")
        
        logger.info(f"  输出文件:")
        for output_file in stats['output_files']:
            logger.info(f"    - {output_file}")
        
        # 步骤3: 加载检查
        if args.save_h5 and stats['successful_saves'] > 0:
            logger.info("=" * 60)
            logger.info("步骤3: 加载检查")
            logger.info("=" * 60)
            
            h5_file = output_dir / f"{args.dataset_name}.h5"
            if h5_file.exists():
                try:
                    dataset = load_h5_dataset(h5_file, load_metadata=True)
                    
                    logger.info(f"✓ 数据集加载成功")
                    logger.info(f"  样本数: {len(dataset['sample_ids'])}")
                    logger.info(f"  输入形状: {dataset['inputs'].shape}")
                    
                    if 'outputs' in dataset and dataset['outputs'] is not None:
                        logger.info(f"  输出形状: {dataset['outputs'].shape}")
                    else:
                        logger.info(f"  输出形状: 无 (输入-only模式)")
                    
                    if 'metadata' in dataset:
                        logger.info(f"  元数据:")
                        for key, value in list(dataset['metadata'].items())[:5]:
                            logger.info(f"    - {key}: {value}")
                    
                    # 检查第一个样本
                    logger.info(f"  第一个样本:")
                    logger.info(f"    - Sample ID: {dataset['sample_ids'][0]}")
                    logger.info(f"    - 输入形状: {dataset['inputs'][0].shape}")
                    
                    if 'outputs' in dataset and dataset['outputs'] is not None:
                        logger.info(f"    - 输出形状: {dataset['outputs'][0].shape}")
                    else:
                        logger.info(f"    - 输出形状: 无 (输入-only模式)")
                    
                    if 'boundary_temperatures' in dataset:
                        logger.info(f"    - 边界温度: {dataset['boundary_temperatures'][0]:.2f} K")
                    
                    logger.info("✓ 数据集验证通过")
                    
                except Exception as e:
                    logger.error(f"✗ 数据集加载失败: {str(e)}")
                    return 1
            else:
                logger.warning(f"H5文件不存在: {h5_file}")
        
        logger.info("=" * 60)
        logger.info("✅ 数据集打包完成!")
        logger.info("=" * 60)
        
        return 0
        
    except Exception as e:
        logger.error(f"执行过程中发生错误: {str(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
