#!/usr/bin/env python3
"""
从样本定义JSON文件独立运行求解器

这个脚本可以独立于数据生成器运行，仅需要 sample_definition.json 文件。

使用方法:
    python scripts/solve_from_definition.py sample_0001/sample_definition.json
    python scripts/solve_from_definition.py sample_0001/sample_definition.json -o output_dir
    python scripts/solve_from_definition.py sample_0001/sample_definition.json --verbose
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

from simdrivesate.solver import solve_from_definition_file


def setup_logging(verbose: bool = False):
    """设置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="从样本定义JSON文件独立运行求解器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法
  python scripts/solve_from_definition.py sample_0001/sample_definition.json
  
  # 指定输出目录
  python scripts/solve_from_definition.py sample_0001/sample_definition.json -o output/
  
  # 详细输出
  python scripts/solve_from_definition.py sample_0001/sample_definition.json --verbose
  
  # 批量处理
  for f in samples/*/sample_definition.json; do
      python scripts/solve_from_definition.py "$f"
  done
"""
    )
    
    # 基本参数
    parser.add_argument("json_file", type=str,
                       help="sample_definition.json 文件路径")
    parser.add_argument("--output", "-o", type=str, default=None,
                       help="输出目录（默认：JSON文件所在目录）")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="详细输出")
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # 检查输入文件
    json_path = Path(args.json_file)
    if not json_path.exists():
        logger.error(f"文件不存在: {json_path}")
        sys.exit(1)
    
    if not json_path.name == "sample_definition.json":
        logger.warning(f"文件名不是 'sample_definition.json'，这可能不是标准的样本定义文件")
    
    try:
        logger.info(f"开始从 {json_path} 运行求解器")
        
        # 运行求解器
        result = solve_from_definition_file(
            json_path=str(json_path),
            output_dir=args.output
        )
        
        if result.success:
            logger.info("=" * 60)
            logger.info("求解成功完成！")
            logger.info(f"最高温度: {result.max_temperature:.2f} K")
            logger.info(f"最低温度: {result.min_temperature:.2f} K")
            logger.info(f"平均温度: {result.average_temperature:.2f} K")
            logger.info("=" * 60)
            
            # 显示输出文件
            output_dir = args.output if args.output else json_path.parent
            output_path = Path(output_dir)
            logger.info(f"输出文件:")
            logger.info(f"  - {output_path / 'temperature.npy'}")
            logger.info(f"  - {output_path / 'heat_source.npy'}")
            
            sys.exit(0)
        else:
            logger.error(f"求解失败: {result.message}")
            sys.exit(1)
            
    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        sys.exit(1)
    except KeyError as e:
        logger.error(f"JSON文件格式错误，缺少字段: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"发生错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

