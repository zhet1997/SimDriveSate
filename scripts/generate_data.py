#!/usr/bin/env python3
"""
数据生成命令行工具

使用方法:
    python generate_data.py --config config.json --samples 100
    python generate_data.py --stage layout --samples 50
    python generate_data.py --stage temperature
    python generate_data.py --stage postprocess
"""

import argparse
import sys
import os
import logging
from pathlib import Path

# 添加项目路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from simdrivesate.data_generation import DataGenerator, DataGenerationConfig, GenerationStage


def setup_logging(verbose: bool = False):
    """设置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="批量数据生成工具")
    
    # 基本参数
    parser.add_argument("--config", "-c", type=str, 
                       help="配置文件路径 (JSON格式)")
    parser.add_argument("--samples", "-n", type=int, default=10,
                       help="生成样本数量 (默认: 10)")
    parser.add_argument("--output", "-o", type=str, default="./data_samples",
                       help="输出目录 (默认: ./data_samples)")
    parser.add_argument("--processes", "-p", type=int, default=None,
                       help="并行进程数 (默认: 自动检测)")
    
    # 阶段控制
    parser.add_argument("--stage", "-s", type=str, 
                       choices=["layout", "temperature", "postprocess", "all"],
                       default="all",
                       help="运行阶段 (默认: all)")
    
    # 其他选项
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="详细输出")
    parser.add_argument("--dry-run", action="store_true",
                       help="仅显示配置，不实际运行")
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    try:
        # 加载配置
        if args.config and Path(args.config).exists():
            logger.info(f"从配置文件加载: {args.config}")
            config = DataGenerationConfig.from_json(args.config)
        else:
            logger.info("使用默认配置")
            config = DataGenerationConfig()
        
        # 应用命令行参数
        config.num_samples = args.samples
        config.output_dir = args.output
        config.num_processes = args.processes
        
        # 设置阶段
        if args.stage == "all":
            config.enabled_stages = [GenerationStage.LAYOUT, GenerationStage.TEMPERATURE, GenerationStage.POSTPROCESS]
        elif args.stage == "layout":
            config.enabled_stages = [GenerationStage.LAYOUT]
        elif args.stage == "temperature":
            config.enabled_stages = [GenerationStage.TEMPERATURE]
        elif args.stage == "postprocess":
            config.enabled_stages = [GenerationStage.POSTPROCESS]
        
        # 显示配置
        logger.info("=== 数据生成配置 ===")
        logger.info(f"样本数量: {config.num_samples}")
        logger.info(f"输出目录: {config.output_dir}")
        logger.info(f"并行进程数: {config.num_processes or '自动检测'}")
        logger.info(f"启用阶段: {[stage.value for stage in config.enabled_stages]}")
        logger.info(f"元件数量范围: {config.component.num_components_range}")
        logger.info(f"网格尺寸: {config.solver.mesh_size}")
        
        if args.dry_run:
            logger.info("干运行模式，不执行实际生成")
            return
        
        # 创建生成器
        logger.info("初始化数据生成器...")
        generator = DataGenerator(config)
        
        # 执行生成
        if args.stage == "all":
            logger.info("开始完整数据生成...")
            results = generator.generate_all()
        elif args.stage == "layout":
            logger.info("开始布局生成...")
            results = generator.generate_layouts()
        elif args.stage == "temperature":
            logger.info("开始温度场计算...")
            results = generator.generate_temperatures()
        elif args.stage == "postprocess":
            logger.info("开始后处理...")
            results = generator.postprocess_samples()
        
        # 统计结果
        if hasattr(results[0], 'success'):
            successful = sum(1 for r in results if r.success)
            logger.info(f"生成完成: {successful}/{len(results)} 个样本成功")
            
            if successful < len(results):
                logger.warning("部分样本生成失败，请检查日志")
        else:
            logger.info(f"生成完成: {len(results)} 个结果")
        
        logger.info(f"输出目录: {Path(config.output_dir).absolute()}")
        
    except KeyboardInterrupt:
        logger.info("用户中断，程序退出")
        sys.exit(1)
    except Exception as e:
        logger.error(f"生成失败: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
