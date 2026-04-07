#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集可视化工具

为已生成的数据集添加可视化文件

使用方法：
    python scripts/visualize_dataset.py \\
        --input /data/wqn/datasets/test_aug_small \\
        --output /data/wqn/datasets/test_aug_small_visualized \\
        --batch-size 10
"""

import sys
import argparse
import logging
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simdrivesate.utils.visualization import (
    plot_temperature_field,
    plot_heat_source_field,
    plot_layout_components,
    plot_cooling_lines
)


def setup_logging(verbose: bool = False):
    """配置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 禁止matplotlib的DEBUG日志
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)


def load_sample_data(sample_dir: Path) -> Optional[Dict]:
    """
    加载样本数据
    
    Args:
        sample_dir: 样本目录
    
    Returns:
        Dict: 样本数据字典，包含配置、温度场、热源等
    """
    try:
        # 尝试加载新格式
        config_path = sample_dir / "sample_definition.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
        else:
            # 回退到旧格式
            config_path = sample_dir / "sample_info.json"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config = json.load(f)
            else:
                return None
        
        # 加载数据文件
        temp_path = sample_dir / "temperature.npy"
        heat_path = sample_dir / "heat_source.npy"
        
        if not temp_path.exists() or not heat_path.exists():
            return None
        
        temperature = np.load(temp_path)
        heat_source = np.load(heat_path)
        
        return {
            'config': config,
            'temperature': temperature,
            'heat_source': heat_source,
            'sample_dir': sample_dir
        }
    
    except Exception as e:
        logging.warning(f"加载样本 {sample_dir.name} 失败: {str(e)}")
        return None


def generate_visualizations(sample_data: Dict, output_dir: Path) -> bool:
    """
    为单个样本生成可视化
    
    Args:
        sample_data: 样本数据字典
        output_dir: 输出目录
    
    Returns:
        bool: 是否成功
    """
    try:
        config = sample_data['config']
        temperature = sample_data['temperature']
        heat_source = sample_data['heat_source']
        
        # 确保输出目录存在
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. 温度场可视化
        temp_plot_path = output_dir / "temperature.png"
        plot_temperature_field(
            temperature=temperature,
            save_path=temp_plot_path,
            title=f"Temperature Field - {output_dir.name}",
            show_colorbar=True
        )
        
        # 2. 热源场可视化
        heat_plot_path = output_dir / "heat_source.png"
        plot_heat_source_field(
            heat_source=heat_source,
            save_path=heat_plot_path,
            title=f"Heat Source Field - {output_dir.name}",
            show_colorbar=True
        )
        
        # 3. 布局组件可视化
        layout_plot_path = output_dir / "layout.png"
        
        # 提取布局信息
        if 'layout_domain' in config:
            if isinstance(config['layout_domain'], dict):
                # 新格式
                domain = [config['layout_domain']['width'], config['layout_domain']['height']]
            else:
                # 旧格式
                domain = config['layout_domain']
        else:
            domain = [1.0, 1.0]  # 默认值
        
        components = config.get('components', [])
        cooling_lines = config.get('cooling_lines', [])
        
        plot_layout_components(
            components=components,
            cooling_lines=cooling_lines,
            domain=domain,
            save_path=layout_plot_path,
            title=f"Layout - {output_dir.name}"
        )
        
        # 4. 冷却线可视化（如果有）
        if cooling_lines:
            cooling_plot_path = output_dir / "cooling_lines.png"
            plot_cooling_lines(
                cooling_lines=cooling_lines,
                domain=domain,
                save_path=cooling_plot_path,
                title=f"Cooling Lines - {output_dir.name}"
            )
        
        return True
    
    except Exception as e:
        logging.error(f"生成可视化失败 {output_dir.name}: {str(e)}")
        return False


def process_dataset(
    input_dir: Path,
    output_dir: Path,
    batch_size: int = 10,
    sample_pattern: str = "*"
) -> Dict:
    """
    处理整个数据集
    
    Args:
        input_dir: 输入数据集目录
        output_dir: 输出目录
        batch_size: 批处理大小
        sample_pattern: 样本匹配模式
    
    Returns:
        Dict: 处理统计信息
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取所有样本目录
    sample_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    
    if not sample_dirs:
        logging.warning(f"在 {input_dir} 中未找到样本目录")
        return {'total': 0, 'success': 0, 'failed': 0}
    
    logging.info(f"找到 {len(sample_dirs)} 个样本")
    
    success_count = 0
    failed_count = 0
    
    # 批处理
    for i in range(0, len(sample_dirs), batch_size):
        batch = sample_dirs[i:i + batch_size]
        
        logging.info(f"处理批次 {i//batch_size + 1}: 样本 {i+1}-{min(i+batch_size, len(sample_dirs))}")
        
        for sample_dir in tqdm(batch, desc="处理样本"):
            # 加载样本数据
            sample_data = load_sample_data(sample_dir)
            if sample_data is None:
                failed_count += 1
                continue
            
            # 创建输出目录
            sample_output_dir = output_dir / sample_dir.name
            
            # 生成可视化
            if generate_visualizations(sample_data, sample_output_dir):
                success_count += 1
            else:
                failed_count += 1
    
    return {
        'total': len(sample_dirs),
        'success': success_count,
        'failed': failed_count
    }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="数据集可视化工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # 基本参数
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='输入数据集目录'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='输出目录'
    )
    
    # 处理选项
    parser.add_argument(
        '--batch-size',
        type=int,
        default=10,
        help='批处理大小（默认：10）'
    )
    parser.add_argument(
        '--sample-pattern',
        type=str,
        default='*',
        help='样本匹配模式（默认：*）'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='最大处理样本数'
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
    
    logger.info("=" * 60)
    logger.info("数据集可视化工具")
    logger.info("=" * 60)
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {args.output}")
    logger.info(f"批处理大小: {args.batch_size}")
    
    try:
        # 处理数据集
        stats = process_dataset(
            input_dir=input_dir,
            output_dir=Path(args.output),
            batch_size=args.batch_size,
            sample_pattern=args.sample_pattern
        )
        
        logger.info("\n" + "=" * 60)
        logger.info("可视化完成")
        logger.info("=" * 60)
        logger.info(f"总样本数: {stats['total']}")
        logger.info(f"成功处理: {stats['success']}")
        logger.info(f"处理失败: {stats['failed']}")
        logger.info("=" * 60)
        
        if stats['failed'] > 0:
            logger.warning(f"有 {stats['failed']} 个样本处理失败")
    
    except Exception as e:
        logger.error(f"可视化处理失败: {str(e)}")
        import traceback
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


