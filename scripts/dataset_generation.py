#!/usr/bin/env python3
"""
完整的数据集生成脚本

这个脚本展示了如何使用 simdrivesate 包从 YAML 配置文件生成完整的数据集。
包括：
1. 从 YAML 配置文件加载配置
2. 生成样本定义（JSON 格式）
3. 运行温度场求解器
4. 生成预处理数据（SDF、坐标等）
5. 生成可视化图像

支持两种运行模式：
- 完整流程模式：一次性执行所有步骤
- 独立阶段模式：分阶段执行，便于调试和分步处理

使用方法：

完整流程模式（默认）：
    python scripts/dataset_generation.py --config <config.yaml> --output ./my_dataset --samples 10
    
    # 跳过预处理步骤
    python scripts/dataset_generation.py --config <config.yaml> --output ./my_dataset --samples 10 --skip_preprocessing

独立阶段模式：
    # 仅生成布局
    python scripts/dataset_generation.py --config <config.yaml> --only-layout
    
    # 仅计算温度场（需要已有布局）
    python scripts/dataset_generation.py --config <config.yaml> --only-temperature
    
    # 仅执行前处理（需要已有布局）
    python scripts/dataset_generation.py --config <config.yaml> --only-preprocess
    
    # 仅执行可视化
    python scripts/dataset_generation.py --config <config.yaml> --only-visualize
"""

import argparse
import time
from pathlib import Path

# 导入 simdrivesate 包
import simdrivesate
from simdrivesate.data_generation import DataGenerator, DataGenerationConfig
from simdrivesate.utils import batch_preprocess_samples
from simdrivesate.utils.visualization import batch_visualize_samples


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='使用 simdrivesate 生成完整数据集')
    parser.add_argument('--config', '-c', required=True, 
                       help='YAML 配置文件路径')
    parser.add_argument('--output', '-o', 
                       help='输出目录（覆盖配置文件中的设置）')
    parser.add_argument('--samples', '-n', type=int,
                       help='样本数量（覆盖配置文件中的设置）')
    parser.add_argument('--skip_preprocessing', action='store_true',
                       help='跳过预处理步骤')
    parser.add_argument('--only-layout', action='store_true',
                       help='仅生成布局JSON')
    parser.add_argument('--only-temperature', action='store_true',
                       help='仅计算温度场（需要已有布局）')
    parser.add_argument('--only-preprocess', action='store_true',
                       help='仅执行前处理（需要已有布局）')
    parser.add_argument('--only-visualize', action='store_true',
                       help='仅执行可视化')
    parser.add_argument('--skip-visualization', action='store_true',
                       help='跳过所有PNG可视化生成，加速大批量数据生成')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("SimDriveSate 完整数据集生成器")
    print("=" * 60)
    
    # 1. 加载配置
    print("\n1. 加载配置文件...")
    config = DataGenerationConfig.from_yaml(args.config)
    print(f"   ✓ 已加载配置: {args.config}")
    
    # 覆盖配置（如果指定）
    if args.output:
        config.output_dir = args.output
        print(f"   ✓ 输出目录已覆盖为: {args.output}")
    
    if args.samples:
        config.num_samples = args.samples
        print(f"   ✓ 样本数量已覆盖为: {args.samples}")
    
    # 2. 创建数据生成器
    print("\n2. 初始化数据生成器...")
    generator = DataGenerator(config)
    print(f"   ✓ 将生成 {config.num_samples} 个样本")
    print(f"   ✓ 输出目录: {config.output_dir}")
    
    # 检查是否使用独立阶段模式
    use_stage_mode = args.only_layout or args.only_temperature or args.only_preprocess or args.only_visualize
    
    if use_stage_mode:
        # 独立阶段执行模式
        print("\n3. 执行独立阶段...")
        
        # 阶段1: 布局生成
        if args.only_layout:
            print("\n   [阶段1] 生成布局...")
            start_time = time.time()
            try:
                results = generator.generate_layouts()
                elapsed_time = time.time() - start_time
                successful = sum(1 for r in results if r.success)
                failed = len(results) - successful
                print(f"   ✓ 布局生成完成")
                print(f"   ✓ 耗时: {elapsed_time:.2f} 秒")
                print(f"   ✓ 成功: {successful}/{len(results)} 个")
                if failed > 0:
                    failed_ids = [r.sample_id for r in results if not r.success]
                    print(f"   ⚠ 失败: {failed} 个，样本ID: {failed_ids}")
            except Exception as e:
                print(f"   ✗ 布局生成失败: {e}")
                import traceback
                traceback.print_exc()
                return 1
        
        # 阶段2: 温度场计算
        if args.only_temperature:
            print("\n   [阶段2] 计算温度场...")
            start_time = time.time()
            try:
                results = generator.generate_temperatures()
                elapsed_time = time.time() - start_time
                successful = sum(1 for r in results if r.success)
                failed = len(results) - successful
                print(f"   ✓ 温度场计算完成")
                print(f"   ✓ 耗时: {elapsed_time:.2f} 秒")
                print(f"   ✓ 成功: {successful}/{len(results)} 个")
                if failed > 0:
                    failed_ids = [r.sample_id for r in results if not r.success]
                    print(f"   ⚠ 失败: {failed} 个，样本ID: {failed_ids}")
            except Exception as e:
                print(f"   ✗ 温度场计算失败: {e}")
                import traceback
                traceback.print_exc()
                return 1
        
        # 阶段3: 前处理
        if args.only_preprocess:
            print("\n   [阶段3] 执行前处理...")
            start_time = time.time()
            try:
                samples_dir = Path(config.output_dir) / "samples"
                result = batch_preprocess_samples(
                    root_dir=str(samples_dir),
                    gen_component_sdf=True,
                    gen_cooling_sdf=True,
                    gen_coords=True,
                    num_sdf_channels=config.num_sdf_channels,
                    gen_heat_source=True,
                    gen_component_source=True
                )
                elapsed_time = time.time() - start_time
                print(f"   ✓ 前处理完成")
                print(f"   ✓ 耗时: {elapsed_time:.2f} 秒")
                print(f"   ✓ 成功: {result['success']}/{result['total']} 个")
                if result['failed'] > 0:
                    print(f"   ⚠ 失败: {result['failed']} 个，样本: {result['failed_samples']}")
            except Exception as e:
                print(f"   ✗ 前处理失败: {e}")
                import traceback
                traceback.print_exc()
                return 1
        
        # 阶段4: 可视化
        if args.only_visualize:
            if args.skip_visualization:
                print("\n   [阶段4] 跳过可视化（--skip-visualization）...")
            else:
                print("\n   [阶段4] 执行可视化...")
                start_time = time.time()
                try:
                    samples_dir = Path(config.output_dir) / "samples"
                    result = batch_visualize_samples(str(samples_dir))
                    elapsed_time = time.time() - start_time
                    print(f"   ✓ 可视化完成")
                    print(f"   ✓ 耗时: {elapsed_time:.2f} 秒")
                    print(f"   ✓ 成功: {result['success']}/{result['total']} 个文件")
                    if result['failed'] > 0:
                        print(f"   ⚠ 失败: {result['failed']} 个文件")
                except Exception as e:
                    print(f"   ✗ 可视化失败: {e}")
                    import traceback
                    traceback.print_exc()
                    return 1
    
    else:
        # 完整流程模式
        # 3. 生成样本
        print("\n3. 生成样本...")
        start_time = time.time()
        
        try:
            results = generator.generate_all()
            elapsed_time = time.time() - start_time
            
            # 统计结果
            successful = sum(1 for r in results if r.success)
            failed = len(results) - successful
            failed_ids = [r.sample_id for r in results if not r.success]
            
            print(f"   ✓ 样本生成完成")
            print(f"   ✓ 耗时: {elapsed_time:.2f} 秒")
            print(f"   ✓ 成功: {successful} 个")
            print(f"   ✓ 失败: {failed} 个")
            
            if failed > 0:
                print(f"   ⚠ 失败样本: {failed_ids}")
                
        except Exception as e:
            print(f"   ✗ 样本生成失败: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    # 4. 生成预处理数据（仅在完整流程模式下执行）
    if not use_stage_mode and not args.skip_preprocessing:
        print("\n4. 生成预处理数据...")
        start_time = time.time()
        
        try:
            samples_dir = Path(config.output_dir) / "samples"
            
            # 批量预处理所有样本（从 samples 目录读取 JSON 文件）
            result = batch_preprocess_samples(
                root_dir=str(samples_dir),
                gen_component_sdf=True,
                gen_cooling_sdf=True,
                gen_coords=True,
                gen_heat_source=True,
                gen_component_source=True
            )
            
            elapsed_time = time.time() - start_time
            print(f"   ✓ 预处理数据生成完成")
            print(f"   ✓ 耗时: {elapsed_time:.2f} 秒")
            print(f"   ✓ 处理样本数: {result['success']}/{result['total']}")
            if result['failed'] > 0:
                print(f"   ⚠ 失败样本: {result['failed_samples']}")
            
        except Exception as e:
            print(f"   ✗ 预处理数据生成失败: {e}")
            import traceback
            traceback.print_exc()
            return 1
    elif not use_stage_mode and args.skip_preprocessing:
        print("\n4. 跳过预处理数据生成...")
    # 在独立阶段模式下，预处理由 --only-preprocess 控制，不在这里执行
    
    # 5. 生成可视化（仅在完整流程模式下执行）
    if not use_stage_mode and not args.skip_visualization:
        print("\n5. 生成可视化...")
        start_time = time.time()
        
        try:
            samples_dir = Path(config.output_dir) / "samples"
            result = batch_visualize_samples(str(samples_dir))
            elapsed_time = time.time() - start_time
            print(f"   ✓ 可视化生成完成")
            print(f"   ✓ 耗时: {elapsed_time:.2f} 秒")
            print(f"   ✓ 成功: {result['success']}/{result['total']} 个文件")
            if result['failed'] > 0:
                print(f"   ⚠ 失败: {result['failed']} 个文件")
        except Exception as e:
            print(f"   ✗ 可视化生成失败: {e}")
            import traceback
            traceback.print_exc()
            # 可视化失败不中断流程，继续执行
    elif not use_stage_mode and args.skip_visualization:
        print("\n5. 跳过可视化生成（--skip-visualization）...")
    
    # 6. 显示结果摘要
    print("\n" + "=" * 60)
    if use_stage_mode:
        print("独立阶段执行完成！")
    else:
        print("数据集生成完成！")
    print("=" * 60)
    
    output_dir = Path(config.output_dir)
    if output_dir.exists():
        print(f"\n输出目录: {output_dir.absolute()}")
        
        # 统计文件
        samples_dir = output_dir / "samples"
        
        if samples_dir.exists():
            sample_dirs = [d for d in samples_dir.iterdir() if d.is_dir()]
            print(f"样本数量: {len(sample_dirs)}")
            
            # 根据执行的阶段显示不同的信息
            if sample_dirs:
                first_sample = sample_dirs[0]
                print(f"\n第一个样本 ({first_sample.name}) 包含的文件:")
                
                # 统计不同类型的文件
                json_files = list(first_sample.glob("*.json"))
                npy_files = list(first_sample.glob("*.npy"))
                png_files = list(first_sample.glob("*.png"))
                
                if json_files:
                    print(f"  JSON文件 ({len(json_files)}):")
                    for file in sorted(json_files):
                        size = file.stat().st_size
                        print(f"    - {file.name}: {size:,} bytes")
                
                if npy_files:
                    print(f"  NumPy文件 ({len(npy_files)}):")
                    for file in sorted(npy_files):
                        size = file.stat().st_size
                        print(f"    - {file.name}: {size:,} bytes")
                
                if png_files:
                    print(f"  可视化图像 ({len(png_files)}):")
                    for file in sorted(png_files):
                        size = file.stat().st_size
                        print(f"    - {file.name}: {size:,} bytes")
    
    # 显示使用说明
    print("\n使用说明:")
    if use_stage_mode:
        if args.only_layout:
            print("- 布局已生成: samples/sample_XXXX/sample_definition.json")
            print("- 下一步: 使用 --only-preprocess 生成前处理数据，或 --only-temperature 计算温度场")
        if args.only_temperature:
            print("- 温度场已计算: samples/sample_XXXX/temperature.npy")
            print("- 下一步: 使用 --only-visualize 生成可视化图像")
        if args.only_preprocess:
            print("- 前处理数据已生成: samples/sample_XXXX/*.npy (SDF、坐标等)")
            print("- 下一步: 使用 --only-visualize 生成可视化图像，或用于训练模型")
        if args.only_visualize:
            print("- 可视化图像已生成: samples/sample_XXXX/*.png")
    else:
        print("- 样本定义文件: samples/sample_XXXX/sample_definition.json")
        print("- 温度场数据: samples/sample_XXXX/temperature.npy")
        print("- 前处理数据: samples/sample_XXXX/*.npy (SDF、坐标等)")
        print("- 可视化图像: samples/sample_XXXX/*.png")
    
    return 0


if __name__ == "__main__":
    exit(main())
