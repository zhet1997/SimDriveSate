#!/usr/bin/env python3
"""
完整的数据集生成示例

这个脚本展示了如何使用 simdrivesate 包从 YAML 配置文件生成完整的数据集。
包括：
1. 从 YAML 配置文件加载配置
2. 生成样本定义（JSON 格式）
3. 运行温度场求解器
4. 生成预处理数据（SDF、坐标等）

使用方法：
    python examples/complete_dataset_generation.py --config tests/test_data_generation/config_template.yaml --output ./my_dataset --samples 10
"""

import argparse
import time
from pathlib import Path

# 导入 simdrivesate 包
import simdrivesate
from simdrivesate.data_generation import DataGenerator, DataGenerationConfig
from simdrivesate.utils import batch_preprocess_samples


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='使用 simdrivesate 生成完整数据集')
    parser.add_argument('--config', '-c', required=True, 
                       help='YAML 配置文件路径')
    parser.add_argument('--output', '-o', 
                       help='输出目录（覆盖配置文件中的设置）')
    parser.add_argument('--samples', '-n', type=int,
                       help='样本数量（覆盖配置文件中的设置）')
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='跳过预处理步骤')
    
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
    
    # 4. 生成预处理数据
    if not args.skip_preprocessing:
        print("\n4. 生成预处理数据...")
        start_time = time.time()
        
        try:
            samples_dir = Path(config.output_dir) / "samples"
            
            # 批量预处理所有样本（从 samples 目录读取 JSON 文件）
            result = batch_preprocess_samples(
                root_dir=str(samples_dir),
                gen_component_sdf=True,
                gen_cooling_sdf=True,
                gen_coords=True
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
    else:
        print("\n4. 跳过预处理数据生成...")
    
    # 5. 显示结果摘要
    print("\n" + "=" * 60)
    print("数据集生成完成！")
    print("=" * 60)
    
    output_dir = Path(config.output_dir)
    if output_dir.exists():
        print(f"\n输出目录: {output_dir.absolute()}")
        
        # 统计文件
        samples_dir = output_dir / "samples"
        layouts_dir = output_dir / "layouts"
        
        if samples_dir.exists():
            sample_dirs = [d for d in samples_dir.iterdir() if d.is_dir()]
            print(f"样本数量: {len(sample_dirs)}")
            
            # 显示第一个样本的内容
            if sample_dirs:
                first_sample = sample_dirs[0]
                print(f"\n第一个样本 ({first_sample.name}) 包含的文件:")
                for file in sorted(first_sample.iterdir()):
                    if file.is_file():
                        size = file.stat().st_size
                        print(f"  - {file.name}: {size:,} bytes")
        
        if layouts_dir.exists():
            layout_dirs = [d for d in layouts_dir.iterdir() if d.is_dir()]
            print(f"\n布局定义数量: {len(layout_dirs)}")
            
            # 显示预处理文件
            if layout_dirs:
                first_layout = layout_dirs[0]
                npy_files = list(first_layout.glob("*.npy"))
                if npy_files:
                    print(f"\n第一个样本的预处理文件:")
                    for file in sorted(npy_files):
                        size = file.stat().st_size
                        print(f"  - {file.name}: {size:,} bytes")
    
    print("\n使用说明:")
    print("- 样本定义文件: layouts/sample_XXXX/sample_definition.json")
    print("- 温度场数据: samples/sample_XXXX/temperature.npy")
    print("- 预处理数据: layouts/sample_XXXX/*.npy")
    print("- 可视化图像: samples/sample_XXXX/*.png")
    
    return 0


if __name__ == "__main__":
    exit(main())
