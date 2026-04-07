#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集批量增强工具

对基础样本应用量纲变换进行数据增强

使用方法：
    python scripts/augment_dataset.py \\
        --input ./base_samples \\
        --output ./augmented_dataset \\
        --coefficient-file ./coeffs.json
    
    或直接指定系数范围：
    python scripts/augment_dataset.py \\
        --input ./base_samples \\
        --output ./augmented_dataset \\
        --n-coefficients 10 \\
        --coeff-range -0.2,0.2
"""

import sys
import argparse
import logging
import json
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simdrivesate.augmentation import (
    augment_dataset,
    generate_coefficient_grid
)


def setup_logging(verbose: bool = False):
    """配置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def load_coefficients_from_file(filepath: Path) -> list:
    """从JSON文件加载系数组"""
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and 'coefficients' in data:
        return data['coefficients']
    else:
        raise ValueError("系数文件格式错误")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="批量数据增强工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # 基本参数
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='输入数据集根目录（包含sample_*目录）'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='输出根目录'
    )
    
    # 系数来源（二选一）
    coeff_group = parser.add_mutually_exclusive_group(required=True)
    coeff_group.add_argument(
        '--coefficient-file',
        type=str,
        help='系数组JSON文件路径'
    )
    coeff_group.add_argument(
        '--n-coefficients',
        type=int,
        help='自动生成的系数组数量'
    )
    
    # 自动生成系数参数
    parser.add_argument(
        '--coeff-range',
        type=str,
        default='-0.2,0.2',
        help='系数范围（如：-0.2,0.2）'
    )
    parser.add_argument(
        '--generation-method',
        type=str,
        choices=['random', 'grid'],
        default='random',
        help='系数生成方法（默认：random）'
    )
    
    # 处理选项
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='最大处理样本数'
    )
    parser.add_argument(
        '--sample-pattern',
        type=str,
        default='sample_*',
        help='样本匹配模式（默认：sample_*）'
    )
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='跳过验证步骤'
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
    
    # 获取系数组
    if args.coefficient_file:
        logger.info(f"从文件加载系数: {args.coefficient_file}")
        coefficient_groups = load_coefficients_from_file(Path(args.coefficient_file))
    else:
        # 解析范围
        coeff_range = tuple(float(x.strip()) for x in args.coeff_range.split(','))
        if len(coeff_range) != 2:
            logger.error("系数范围必须是两个值：min,max")
            sys.exit(1)
        
        logger.info(f"自动生成 {args.n_coefficients} 组系数")
        logger.info(f"  范围: {coeff_range}")
        logger.info(f"  方法: {args.generation_method}")
        
        coefficient_groups = generate_coefficient_grid(
            n_samples=args.n_coefficients,
            coeff_range=coeff_range,
            method=args.generation_method
        )
    
    logger.info("=" * 60)
    logger.info("批量数据增强工具")
    logger.info("=" * 60)
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"系数组数量: {len(coefficient_groups)}")
    logger.info(f"样本匹配: {args.sample_pattern}")
    if args.max_samples:
        logger.info(f"最大样本数: {args.max_samples}")
    logger.info(f"验证: {not args.no_validate}")
    
    # 显示前几组系数
    logger.info("\n前5组系数示例:")
    for i, coeffs in enumerate(coefficient_groups[:5], 1):
        logger.info(f"  {i}. {coeffs}")
    
    try:
        # 执行批量增强
        logger.info("\n开始批量增强...")
        stats = augment_dataset(
            input_root=input_dir,
            output_root=output_dir,
            coefficient_groups=coefficient_groups,
            sample_pattern=args.sample_pattern,
            max_samples=args.max_samples,
            validate=not args.no_validate
        )
        
        # 保存统计信息
        stats_file = output_dir / "augmentation_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info("\n" + "=" * 60)
        logger.info("批量增强完成")
        logger.info("=" * 60)
        logger.info(f"总样本数: {stats['total_samples']}")
        logger.info(f"系数组数: {stats['total_coefficients']}")
        logger.info(f"成功增强: {stats['successful_augmentations']}")
        logger.info(f"失败增强: {stats['failed_augmentations']}")
        logger.info(f"统计信息已保存: {stats_file}")
        logger.info("=" * 60)
        
        if stats['failed_augmentations'] > 0:
            logger.warning(f"\n有 {stats['failed_augmentations']} 个增强失败")
            logger.warning("查看统计文件了解详情")
    
    except Exception as e:
        logger.error(f"批量增强失败: {str(e)}")
        import traceback
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


