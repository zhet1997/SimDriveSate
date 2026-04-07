#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集打包脚本

用于将生成的样本数据批量打包成机器学习格式（h5py, MAT）

使用方法：
    # 基本用法
    python scripts/package_dataset.py --input ./heat_dataset/samples --output ./packaged_data
    
    # 指定样本范围
    python scripts/package_dataset.py --input ./heat_dataset/samples --output ./packaged_data --start 0 --end 100
    
    # 跳过验证
    python scripts/package_dataset.py --input ./heat_dataset/samples --output ./packaged_data --no-validate
    
    # 仅保存h5格式
    python scripts/package_dataset.py --input ./heat_dataset/samples --output ./packaged_data --format h5
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# 添加项目路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from simdrivesate.utils import (
    collect_and_package_dataset,
    batch_preprocess_samples,
    get_existing_sample_ids
)


def setup_logging(verbose: bool = False):
    """配置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="批量打包数据集为机器学习格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # 基本参数
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='样本数据根目录（包含sample_0000, sample_0001等子目录）'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='输出目录'
    )
    parser.add_argument(
        '--name',
        type=str,
        default='heat_dataset',
        help='数据集名称（默认：heat_dataset）'
    )
    
    # 样本范围
    parser.add_argument(
        '--start',
        type=int,
        default=None,
        help='起始样本ID（包含）'
    )
    parser.add_argument(
        '--end',
        type=int,
        default=None,
        help='结束样本ID（不包含）'
    )
    
    # 预处理选项
    parser.add_argument(
        '--preprocess',
        action='store_true',
        help='在打包前先预处理样本（生成SDF和坐标网格）'
    )
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='跳过数据验证步骤'
    )
    
    # 输出格式
    parser.add_argument(
        '--format',
        type=str,
        choices=['all', 'h5', 'mat'],
        default='all',
        help='输出格式（默认：all）'
    )
    
    # 通道配置
    parser.add_argument(
        '--uniform-cooling-temp',
        action='store_true',
        default=True,
        help='使用统一的边界温度填充cooling_temp通道（推荐，默认启用）'
    )
    
    # 其他选项
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='显示详细日志'
    )
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # 验证路径
    input_dir = Path(args.input)
    if not input_dir.exists():
        logger.error(f"输入目录不存在: {input_dir}")
        sys.exit(1)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("数据集打包工具")
    logger.info("=" * 60)
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"数据集名称: {args.name}")
    
    # 获取样本ID列表
    all_sample_ids = get_existing_sample_ids(input_dir)
    logger.info(f"发现 {len(all_sample_ids)} 个样本")
    
    # 筛选样本范围
    if args.start is not None or args.end is not None:
        start = args.start if args.start is not None else 0
        end = args.end if args.end is not None else max(all_sample_ids) + 1
        sample_ids = [sid for sid in all_sample_ids if start <= sid < end]
        logger.info(f"筛选样本范围 [{start}, {end}): {len(sample_ids)} 个样本")
    else:
        sample_ids = all_sample_ids
    
    if len(sample_ids) == 0:
        logger.error("没有找到有效样本")
        sys.exit(1)
    
    # 预处理步骤
    if args.preprocess:
        logger.info("=" * 60)
        logger.info("步骤1: 预处理样本")
        logger.info("=" * 60)
        
        preprocess_stats = batch_preprocess_samples(
            input_dir,
            sample_pattern="sample_*",
            generate_sdf=True,
            generate_coords=True
        )
        
        logger.info(f"预处理完成: 成功 {preprocess_stats['success']}/{preprocess_stats['total']}")
        
        if preprocess_stats['failed'] > 0:
            logger.warning(f"预处理失败 {preprocess_stats['failed']} 个样本")
    
    # 打包步骤
    logger.info("=" * 60)
    logger.info("步骤2: 打包数据集")
    logger.info("=" * 60)
    
    # 确定输出格式
    save_h5 = args.format in ['all', 'h5']
    save_mat = args.format in ['all', 'mat']
    
    # 执行打包
    stats = collect_and_package_dataset(
        root_dir=input_dir,
        output_dir=output_dir,
        dataset_name=args.name,
        sample_ids=sample_ids,
        validate_samples=not args.no_validate,
        save_h5=save_h5,
        save_mat=save_mat,
        use_uniform_cooling_temp=args.uniform_cooling_temp
    )
    
    # 打印最终统计
    logger.info("=" * 60)
    logger.info("打包完成！")
    logger.info("=" * 60)
    logger.info(f"总样本数: {stats['total_samples']}")
    logger.info(f"有效样本: {stats['valid_samples']}")
    logger.info(f"成功保存: {stats['successful_saves']}")
    
    if stats['invalid_samples'] > 0:
        logger.warning(f"无效样本: {stats['invalid_samples']}")
    
    if stats['failed_saves'] > 0:
        logger.warning(f"保存失败: {stats['failed_saves']}")
    
    logger.info("\n输出文件:")
    for output_file in stats['output_files']:
        logger.info(f"  - {output_file}")
    
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

