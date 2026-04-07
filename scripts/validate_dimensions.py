#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
量纲变换验证工具

验证单个样本的量纲变换是否符合物理约束

使用方法：
    python scripts/validate_dimensions.py \\
        --sample ./samples/sample_0001 \\
        --coefficients 0.1,0.2,0.3 \\
        --solve-verify
"""

import sys
import argparse
import logging
import json
import numpy as np
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simdrivesate.augmentation import (
    define_dimensional_constraints,
    find_orthogonal_basis,
    calculate_alpha_vector,
    calculate_scaling_factors,
    transform_sample,
    validate_transformation,
    check_physical_constraints,
    solve_and_compare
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
        description="量纲变换验证工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # 基本参数
    parser.add_argument(
        '--sample', '-s',
        type=str,
        required=True,
        help='样本目录路径'
    )
    parser.add_argument(
        '--coefficients', '-c',
        type=str,
        required=True,
        help='系数组，用逗号分隔（如：0.1,0.2,0.3）'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='输出目录（保存变换后的样本）'
    )
    
    # 验证选项
    parser.add_argument(
        '--solve-verify',
        action='store_true',
        help='使用求解器验证变换'
    )
    parser.add_argument(
        '--solver-module',
        type=str,
        default=None,
        help='求解器模块路径'
    )
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='跳过理论验证'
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
    sample_dir = Path(args.sample)
    if not sample_dir.exists():
        logger.error(f"样本目录不存在: {sample_dir}")
        sys.exit(1)
    
    # 解析系数
    try:
        coefficients = [float(c.strip()) for c in args.coefficients.split(',')]
        if len(coefficients) != 3:
            logger.error(f"需要3个系数，得到{len(coefficients)}个")
            sys.exit(1)
    except ValueError as e:
        logger.error(f"系数解析失败: {str(e)}")
        sys.exit(1)
    
    logger.info("=" * 60)
    logger.info("量纲变换验证工具")
    logger.info("=" * 60)
    logger.info(f"样本: {sample_dir}")
    logger.info(f"系数: {coefficients}")
    
    try:
        # 加载原始数据
        logger.info("\n加载原始数据...")
        with open(sample_dir / "sample_info.json", 'r') as f:
            original_config = json.load(f)
        
        original_temp = np.load(sample_dir / "temperature.npy")
        original_heat = np.load(sample_dir / "heat_source.npy")
        
        logger.info(f"  布局域: {original_config['layout_domain']}")
        logger.info(f"  边界温度: {original_config['boundary_temperature']:.2f}K")
        logger.info(f"  温度场范围: [{original_temp.min():.1f}, {original_temp.max():.1f}] K")
        
        # 计算缩放系数
        logger.info("\n计算缩放系数...")
        kappa_dim = define_dimensional_constraints()
        basis = find_orthogonal_basis(kappa_dim)
        alpha = calculate_alpha_vector(basis, coefficients)
        scales = calculate_scaling_factors(alpha)
        
        # 执行变换
        logger.info("\n执行量纲变换...")
        scaled_config, scaled_temp, scaled_heat = transform_sample(
            original_config, original_temp, original_heat, scales
        )
        
        logger.info(f"  缩放布局域: {scaled_config['layout_domain']}")
        logger.info(f"  缩放边界温度: {scaled_config['boundary_temperature']:.2f}K")
        logger.info(f"  缩放温度场范围: [{scaled_temp.min():.1f}, {scaled_temp.max():.1f}] K")
        
        # 理论验证
        if not args.no_validate:
            logger.info("\n理论验证...")
            is_valid, msg = validate_transformation(
                original_config, scaled_config, scales
            )
            if is_valid:
                logger.info(f"  ✓ {msg}")
            else:
                logger.error(f"  ✗ {msg}")
                sys.exit(1)
            
            # 物理约束检查
            is_valid, msg = check_physical_constraints(scaled_config)
            if is_valid:
                logger.info(f"  ✓ {msg}")
            else:
                logger.warning(f"  ⚠ {msg}")
        
        # 求解器验证
        if args.solve_verify:
            logger.info("\n求解器验证...")
            solved_temp, residual_stats = solve_and_compare(
                scaled_config,
                scaled_temp,
                solver_module=args.solver_module
            )
            
            if solved_temp is not None and residual_stats is not None:
                logger.info("  验证完成:")
                logger.info(f"    RMSE: {residual_stats['rmse']:.4f}")
                logger.info(f"    MAE: {residual_stats['mae']:.4f}")
                logger.info(f"    Max: {residual_stats['max_abs']:.4f}")
            else:
                logger.warning("  求解器验证失败（可能无可用求解器）")
        
        # 保存结果
        if args.output is not None:
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"\n保存变换结果到: {output_dir}")
            
            # 1) 旧格式：sample_info.json（保留）
            with open(output_dir / "sample_info.json", 'w') as f:
                json.dump(scaled_config, f, indent=2, ensure_ascii=False)
            
            # 2) 新格式：sample_definition.json（复用统一接口）
            from simdrivesate.layout.sample_def import SampleDefinition
            from simdrivesate.utils.sample_io import save_sample_definition
            
            # 解析 mesh_size（由温度矩阵尺寸推断）
            try:
                mesh_h, mesh_w = scaled_temp.shape[:2]
                mesh_size = [int(mesh_h), int(mesh_w)]
            except Exception:
                mesh_size = [256, 256]
            
            # 解析导热率（兼容字段）
            try:
                if "thermal_conductivity" in scaled_config:
                    kappa = float(scaled_config["thermal_conductivity"])
                elif "solver_config" in scaled_config and "thermal_conductivity" in scaled_config["solver_config"]:
                    kappa = float(scaled_config["solver_config"]["thermal_conductivity"])
                else:
                    kappa = 1.0
            except Exception:
                kappa = 1.0
            
            # 组装 solver_config
            solver_config = {
                "mesh_size": mesh_size,
                "boundary_temperature": float(scaled_config["boundary_temperature"]),
                "thermal_conductivity": kappa,
                "numerical_tolerance": 1e-8
            }
            
            # 解析 sample_id
            try:
                # 从输入样本目录名推断
                name = Path(args.sample).name
                sample_id = int(''.join([c for c in name if c.isdigit()]))
            except Exception:
                sample_id = 0
            
            # 布局域转 tuple
            layout_domain = scaled_config["layout_domain"]
            if isinstance(layout_domain, dict):
                layout_tuple = (layout_domain["width"], layout_domain["height"])
            else:
                layout_tuple = tuple(layout_domain)
            
            sample_def = SampleDefinition(
                sample_id=sample_id,
                layout_domain=layout_tuple,
                components=scaled_config.get("components", []),
                cooling_lines=scaled_config.get("cooling_lines", []),
                solver_config=solver_config,
                units=scaled_config.get("units", None)
            )
            save_sample_definition(sample_def, str(output_dir))
            
            # 保存数据
            np.save(output_dir / "temperature.npy", scaled_temp)
            np.save(output_dir / "heat_source.npy", scaled_heat)
            
            # 保存缩放信息
            transform_info = {
                'coefficients': coefficients,
                'alpha_vector': alpha.tolist(),
                'scaling_factors': scales,
                'original_domain': original_config['layout_domain'],
                'scaled_domain': scaled_config['layout_domain']
            }
            with open(output_dir / "transform_info.json", 'w') as f:
                json.dump(transform_info, f, indent=2)
            
            logger.info("  结果已保存 (sample_info.json + sample_definition.json)")
        
        logger.info("\n" + "=" * 60)
        logger.info("验证完成")
        logger.info("=" * 60)
    
    except Exception as e:
        logger.error(f"验证失败: {str(e)}")
        import traceback
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


