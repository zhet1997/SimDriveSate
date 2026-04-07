#!/usr/bin/env python3
"""
数据生成模块演示脚本

演示如何使用数据生成模块进行批量数据生成
生成数量设置为2个样本，便于快速测试
"""

import os
import sys
import tempfile
import shutil
import logging
from pathlib import Path

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from simdrivesate.data_generation import DataGenerator, DataGenerationConfig, GenerationStage

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def demo_full_generation():
    """演示1：完整数据生成流程"""
    print("=" * 60)
    print("演示1：完整数据生成流程")
    print("=" * 60)
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    print(f"使用临时目录: {temp_dir}")
    
    try:
        # 创建配置
        config = DataGenerationConfig(
            num_samples=2,  # 只生成2个样本
            output_dir=temp_dir,
            num_processes=1,  # 单进程便于观察
            enabled_stages=[GenerationStage.LAYOUT, GenerationStage.TEMPERATURE, GenerationStage.POSTPROCESS]
        )
        
        # 简化配置以提高演示速度
        config.component.num_components_range = (1, 2)
        config.component.max_sampling_attempts = 20
        config.solver.mesh_size = (64, 64)
        config.cooling.max_attempts = 10
        
        print(f"配置信息:")
        print(f"  - 样本数量: {config.num_samples}")
        print(f"  - 输出目录: {config.output_dir}")
        print(f"  - 网格尺寸: {config.solver.mesh_size}")
        print(f"  - 元件数量范围: {config.component.num_components_range}")
        
        # 创建生成器
        generator = DataGenerator(config)
        print(f"\n✓ 生成器创建成功")
        
        # 生成所有样本
        print(f"\n开始生成 {config.num_samples} 个样本...")
        results = generator.generate_all()
        
        # 统计结果
        successful = sum(1 for r in results if r.success)
        print(f"\n生成结果: {successful}/{len(results)} 个样本成功")
        
        # 显示详细结果
        for i, result in enumerate(results):
            status = "✓ 成功" if result.success else "✗ 失败"
            print(f"  样本 {i}: {status} - {result.message}")
        
        # 检查输出文件
        print(f"\n输出文件结构:")
        output_path = Path(temp_dir)
        for subdir in ["layouts", "temperatures", "samples"]:
            subdir_path = output_path / subdir
            if subdir_path.exists():
                files = list(subdir_path.glob("*"))
                print(f"  {subdir}/: {len(files)} 个文件")
                if files:
                    print(f"    示例: {files[0].name}")
        
        return True
        
    except Exception as e:
        print(f"✗ 演示失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"\n清理临时目录: {temp_dir}")
    


def demo_stage_by_stage():
    """演示2：分阶段生成"""
    print("\n" + "=" * 60)
    print("演示2：分阶段生成")
    print("=" * 60)
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    print(f"使用临时目录: {temp_dir}")
    
    try:
        # 创建配置
        config = DataGenerationConfig(
            num_samples=2,
            output_dir=temp_dir,
            num_processes=1
        )
        
        # 简化配置
        config.component.num_components_range = (1, 1)
        config.component.max_sampling_attempts = 15
        config.solver.mesh_size = (12, 12)
        config.cooling.max_attempts = 8
        
        generator = DataGenerator(config)
        
        # 阶段1：生成布局
        print(f"\n阶段1：生成布局")
        layout_results = generator.generate_layouts()
        successful_layouts = sum(1 for r in layout_results if r.success)
        print(f"  结果: {successful_layouts}/{len(layout_results)} 个布局成功")
        
        # 检查布局文件
        layout_files = list(Path(temp_dir).glob("layouts/layout_*.json"))
        print(f"  生成文件: {len(layout_files)} 个布局文件")
        
        # 阶段2：计算温度场（如果有布局文件）
        if layout_files:
            print(f"\n阶段2：计算温度场")
            temp_results = generator.generate_temperatures()
            successful_temps = sum(1 for r in temp_results if r.success)
            print(f"  结果: {successful_temps}/{len(temp_results)} 个温度场成功")
            
            # 检查温度场文件
            temp_files = list(Path(temp_dir).glob("temperatures/temperature_*.json"))
            print(f"  生成文件: {len(temp_files)} 个温度场文件")
            
            # 阶段3：后处理（如果有温度场文件）
            if temp_files:
                print(f"\n阶段3：后处理")
                final_results = generator.postprocess_samples()
                successful_final = sum(1 for r in final_results if r.success)
                print(f"  结果: {successful_final}/{len(final_results)} 个样本成功")
                
                # 检查最终样本
                sample_dirs = list(Path(temp_dir).glob("samples/sample_*"))
                print(f"  生成文件: {len(sample_dirs)} 个样本目录")
                
                if sample_dirs:
                    sample_dir = sample_dirs[0]
                    files = list(sample_dir.glob("*"))
                    print(f"    示例样本内容: {[f.name for f in files]}")
        else:
            print(f"\n阶段2-3：跳过（无布局文件）")
        
        return True
        
    except Exception as e:
        print(f"✗ 演示失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"\n清理临时目录: {temp_dir}")


def demo_layout_only():
    """演示3：仅生成布局"""
    print("\n" + "=" * 60)
    print("演示3：仅生成布局")
    print("=" * 60)
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    print(f"使用临时目录: {temp_dir}")
    
    try:
        # 创建配置（只启用布局阶段）
        config = DataGenerationConfig(
            num_samples=2,
            output_dir=temp_dir,
            num_processes=1,
            enabled_stages=[GenerationStage.LAYOUT]
        )
        
        # 简化配置
        config.component.num_components_range = (1, 2)
        config.component.max_sampling_attempts = 10
        config.solver.mesh_size = (8, 8)
        config.cooling.max_attempts = 5
        
        generator = DataGenerator(config)
        
        # 生成布局
        print(f"\n开始生成 {config.num_samples} 个布局...")
        layout_results = generator.generate_layouts()
        
        successful = sum(1 for r in layout_results if r.success)
        print(f"\n布局生成结果: {successful}/{len(layout_results)} 个成功")
        
        # 显示详细结果
        for i, result in enumerate(layout_results):
            status = "✓ 成功" if result.success else "✗ 失败"
            print(f"  布局 {i}: {status} - {result.message}")
            if result.success:
                print(f"    布局域: {result.layout_domain}")
                print(f"    元件数量: {len(result.components)}")
                print(f"    散热线数量: {len(result.cooling_lines)}")
        
        # 检查输出文件
        layout_files = list(Path(temp_dir).glob("layouts/layout_*.json"))
        print(f"\n生成文件: {len(layout_files)} 个布局文件")
        
        if layout_files:
            print(f"  文件列表:")
            for file in layout_files:
                print(f"    {file.name}")
        
        return True
        
    except Exception as e:
        print(f"✗ 演示失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"\n清理临时目录: {temp_dir}")


def demo_config_management():
    """演示4：配置管理和YAML导入"""
    print("\n" + "=" * 60)
    print("演示4：配置管理和YAML导入")
    print("=" * 60)
    
    try:
        # 创建配置
        config = DataGenerationConfig(
            num_samples=2,
            output_dir="./demo_output",
            num_processes=1
        )
        
        # 自定义配置
        if isinstance(config.component.num_components_range, tuple):
            config.component.num_components_range = (2, 3)
        else:
            config.component.num_components_range.min = 2
            config.component.num_components_range.max = 3
        
        config.solver.mesh_size = (32, 32)
        
        print(f"原始配置:")
        print(f"  样本数量: {config.num_samples}")
        print(f"  元件数量范围: {config.component.num_components_range}")
        print(f"  网格尺寸: {config.solver.mesh_size}")
        
        # 测试配置序列化
        print(f"\n测试配置序列化...")
        config_dict = config.to_dict()
        print(f"✓ 配置转字典成功")
        
        # 从字典创建新配置
        new_config = DataGenerationConfig.from_dict(config_dict)
        print(f"✓ 从字典创建配置成功")
        
        # 验证数据一致性
        assert new_config.num_samples == config.num_samples
        assert new_config.solver.mesh_size == config.solver.mesh_size
        print(f"✓ 配置数据一致性验证通过")
        
        # 测试JSON序列化
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
        config.to_json(temp_file.name)
        print(f"✓ 配置保存到JSON文件: {temp_file.name}")
        
        # 从JSON加载
        loaded_config = DataGenerationConfig.from_json(temp_file.name)
        print(f"✓ 从JSON文件加载配置成功")
        
        # 验证加载的配置
        assert loaded_config.num_samples == config.num_samples
        print(f"✓ JSON序列化验证通过")
        
        # 测试YAML配置加载
        print(f"\n测试YAML配置加载...")
        yaml_file = "config_template.yaml"
        if os.path.exists(yaml_file):
            yaml_config = DataGenerationConfig.from_yaml(yaml_file)
            print(f"✓ 从YAML文件加载配置成功")
            print(f"  YAML配置样本数量: {yaml_config.num_samples}")
            print(f"  YAML配置网格尺寸: {yaml_config.solver.mesh_size}")
            print(f"  YAML配置元件数量范围: {yaml_config.component.num_components_range.min}-{yaml_config.component.num_components_range.max}")
        else:
            print(f"⚠ YAML配置文件不存在: {yaml_file}")
        
        # 清理临时文件
        os.unlink(temp_file.name)
        
        return True
        
    except Exception as e:
        print(f"✗ 演示失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def demo_serial_vs_parallel():
    """演示5：串行和并行计算速度对比"""
    print("\n" + "=" * 60)
    print("演示5：串行和并行计算速度对比")
    print("=" * 60)
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    print(f"使用临时目录: {temp_dir}")
    
    try:
        import time
        
        # 测试样本数量
        test_samples = 4
        
        print(f"测试样本数量: {test_samples}")
        
        # 串行计算测试
        print(f"\n1. 串行计算测试（单进程）")
        serial_config = DataGenerationConfig(
            num_samples=test_samples,
            output_dir=temp_dir + "/serial",
            num_processes=1,  # 单进程
            enabled_stages=[GenerationStage.LAYOUT]  # 只测试布局生成
        )
        
        # 简化配置以提高速度
        if isinstance(serial_config.component.num_components_range, tuple):
            serial_config.component.num_components_range = (1, 2)
        else:
            serial_config.component.num_components_range.min = 1
            serial_config.component.num_components_range.max = 2
        serial_config.component.max_sampling_attempts = 10
        serial_config.solver.mesh_size = (8, 8)
        serial_config.cooling.max_attempts = 5
        
        serial_generator = DataGenerator(serial_config)
        
        start_time = time.time()
        serial_results = serial_generator.generate_layouts()
        serial_time = time.time() - start_time
        
        serial_successful = sum(1 for r in serial_results if r.success)
        print(f"  串行结果: {serial_successful}/{len(serial_results)} 个布局成功")
        print(f"  串行耗时: {serial_time:.2f} 秒")
        
        # 并行计算测试
        print(f"\n2. 并行计算测试（多进程）")
        parallel_config = DataGenerationConfig(
            num_samples=test_samples,
            output_dir=temp_dir + "/parallel",
            num_processes=4,  # 4个进程
            enabled_stages=[GenerationStage.LAYOUT]  # 只测试布局生成
        )
        
        # 使用相同的简化配置
        if isinstance(parallel_config.component.num_components_range, tuple):
            parallel_config.component.num_components_range = (1, 2)
        else:
            parallel_config.component.num_components_range.min = 1
            parallel_config.component.num_components_range.max = 2
        parallel_config.component.max_sampling_attempts = 10
        parallel_config.solver.mesh_size = (8, 8)
        parallel_config.cooling.max_attempts = 5
        
        parallel_generator = DataGenerator(parallel_config)
        
        start_time = time.time()
        parallel_results = parallel_generator.generate_layouts()
        parallel_time = time.time() - start_time
        
        parallel_successful = sum(1 for r in parallel_results if r.success)
        print(f"  并行结果: {parallel_successful}/{len(parallel_results)} 个布局成功")
        print(f"  并行耗时: {parallel_time:.2f} 秒")
        
        # 速度对比分析
        print(f"\n3. 速度对比分析")
        if serial_time > 0 and parallel_time > 0:
            speedup = serial_time / parallel_time
            efficiency = speedup / 4 * 100  # 4个进程的理论效率
            
            print(f"  加速比: {speedup:.2f}x")
            print(f"  并行效率: {efficiency:.1f}%")
            
            if speedup > 1:
                print(f"  ✓ 并行计算比串行计算快 {speedup:.2f} 倍")
            else:
                print(f"  ⚠ 并行计算没有明显优势（可能由于样本数量较少）")
        else:
            print(f"  ⚠ 无法计算速度对比（时间测量异常）")
        
        # 文件数量验证
        serial_files = len(list(Path(temp_dir + "/serial").glob("layouts/layout_*.json")))
        parallel_files = len(list(Path(temp_dir + "/parallel").glob("layouts/layout_*.json")))
        
        print(f"\n4. 文件生成验证")
        print(f"  串行生成文件: {serial_files} 个")
        print(f"  并行生成文件: {parallel_files} 个")
        
        if serial_files == parallel_files == test_samples:
            print(f"  ✓ 文件生成数量正确")
        else:
            print(f"  ⚠ 文件生成数量异常")
        
        return True
        
    except Exception as e:
        print(f"✗ 演示失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"\n清理临时目录: {temp_dir}")


def main():
    """主函数"""
    print("数据生成模块演示开始")
    print("生成数量设置为2个样本，便于快速测试")
    
    success_count = 0
    total_demos = 5
    
    # 运行演示
    if demo_full_generation():
        success_count += 1
    
    if demo_stage_by_stage():
        success_count += 1
    
    if demo_layout_only():
        success_count += 1
    
    if demo_config_management():
        success_count += 1
    
    if demo_serial_vs_parallel():
        success_count += 1
    
    # 输出结果
    print("\n" + "=" * 60)
    print("演示结果总结")
    print("=" * 60)
    print(f"通过: {success_count}/{total_demos}")
    
    if success_count == total_demos:
        print("✓ 所有演示成功完成！")
        print("\n数据生成模块功能正常，可以用于批量数据生成。")
        print("包括：完整流程、分阶段生成、仅布局生成、配置管理、串行并行对比")
        return 0
    else:
        print("✗ 部分演示失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
