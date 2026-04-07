#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集t-SNE分析工具

对两个数据集进行t-SNE降维和可视化对比

使用方法：
    python scripts/analyze_dataset.py \\
        --dataset1 ./dataset_v1 \\
        --dataset2 ./dataset_v2 \\
        --output ./analysis_results \\
        --perplexity 30,50
"""

import sys
import argparse
import logging
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simdrivesate.analysis import (
    compare_datasets_tsne,
    plot_tsne_comparison,
    plot_sample_count_comparison,
    save_tsne_statistics
)


def setup_logging(verbose: bool = False):
    """配置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 禁止matplotlib的DEBUG日志，避免大量字体查找信息
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="数据集t-SNE分析和对比工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # 基本参数
    parser.add_argument(
        '--dataset1',
        type=str,
        required=True,
        help='第一个数据集根目录'
    )
    parser.add_argument(
        '--dataset2',
        type=str,
        required=True,
        help='第二个数据集根目录'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='输出目录'
    )
    
    # t-SNE参数
    parser.add_argument(
        '--feature',
        type=str,
        default='temperature',
        help='特征名称（默认：temperature）'
    )
    parser.add_argument(
        '--perplexity',
        type=str,
        default='30',
        help='t-SNE困惑度参数，用逗号分隔多个值（如30,50）'
    )
    parser.add_argument(
        '--no-pca',
        action='store_true',
        help='不使用PCA预降维'
    )
    parser.add_argument(
        '--pca-components',
        type=int,
        default=50,
        help='PCA目标维度（默认：50）'
    )
    
    # 数据集名称
    parser.add_argument(
        '--name1',
        type=str,
        default='Dataset 1',
        help='数据集1显示名称'
    )
    parser.add_argument(
        '--name2',
        type=str,
        default='Dataset 2',
        help='数据集2显示名称'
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
    dataset1 = Path(args.dataset1)
    dataset2 = Path(args.dataset2)
    output_dir = Path(args.output)
    
    if not dataset1.exists():
        logger.error(f"数据集1不存在: {dataset1}")
        sys.exit(1)
    
    if not dataset2.exists():
        logger.error(f"数据集2不存在: {dataset2}")
        sys.exit(1)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 解析perplexity值
    perplexity_values = [int(p.strip()) for p in args.perplexity.split(',')]
    
    logger.info("=" * 60)
    logger.info("数据集t-SNE分析工具")
    logger.info("=" * 60)
    logger.info(f"数据集1: {dataset1} ({args.name1})")
    logger.info(f"数据集2: {dataset2} ({args.name2})")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"特征: {args.feature}")
    logger.info(f"Perplexity值: {perplexity_values}")
    logger.info(f"PCA预降维: {not args.no_pca}")
    
    # 数据集名称映射
    dataset_names = {
        'dataset1': args.name1,
        'dataset2': args.name2
    }
    
    # 对每个perplexity值执行分析
    for perplexity in perplexity_values:
        logger.info("=" * 60)
        logger.info(f"处理 perplexity={perplexity}")
        logger.info("=" * 60)
        
        try:
            # 执行t-SNE分析
            result = compare_datasets_tsne(
                dataset1_root=dataset1,
                dataset2_root=dataset2,
                feature_name=args.feature,
                perplexity=perplexity,
                use_pca=not args.no_pca,
                pca_components=args.pca_components
            )
            
            # 生成可视化
            plot_path = output_dir / f"tsne_comparison_perplexity_{perplexity}.png"
            plot_tsne_comparison(
                features_tsne=result['features_tsne'],
                labels=result['labels'],
                save_path=plot_path,
                title=f't-SNE Comparison (Perplexity={perplexity})',
                dataset_names=dataset_names
            )
            
            # 保存统计信息
            stats_path = output_dir / f"tsne_stats_perplexity_{perplexity}.csv"
            save_tsne_statistics(result, stats_path)
            
            logger.info(f"结果已保存:")
            logger.info(f"  图像: {plot_path}")
            logger.info(f"  统计: {stats_path}")
        
        except Exception as e:
            logger.error(f"处理 perplexity={perplexity} 失败: {str(e)}")
            continue
    
    # 生成样本数量对比图
    try:
        result = compare_datasets_tsne(
            dataset1_root=dataset1,
            dataset2_root=dataset2,
            feature_name=args.feature,
            perplexity=perplexity_values[0],
            use_pca=not args.no_pca
        )
        
        count_plot_path = output_dir / "sample_count_comparison.png"
        plot_sample_count_comparison(result, count_plot_path)
        logger.info(f"样本数量对比图已保存: {count_plot_path}")
    except Exception as e:
        logger.warning(f"生成样本数量对比图失败: {str(e)}")
    
    logger.info("=" * 60)
    logger.info("分析完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()


