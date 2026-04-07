#!/usr/bin/env python3
"""
测试 JSON 格式的完整工作流

验证：
1. 从 JSON 生成预处理数据（SDF、坐标）
2. 从 JSON 运行求解器
3. 可视化结果
"""

import sys
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# 添加项目路径
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from simdrivesate.layout import SampleDefinition
from simdrivesate.utils import (
    preprocess_sample_from_json,
    visualize_layout_from_json
)
from simdrivesate.solver import solve_from_definition_file


def test_complete_workflow():
    """测试完整工作流"""
    print("=" * 60)
    print("测试 JSON 格式的完整工作流")
    print("=" * 60)
    
    json_file = "example_output/sample_definition.json"
    
    # 1. 验证 JSON 格式
    print("\n1. 验证 JSON 格式...")
    sample_def = SampleDefinition.from_json(json_file)
    is_valid, msg = sample_def.validate()
    print(f"   ✓ {msg}")
    
    # 2. 生成预处理数据
    print("\n2. 生成预处理数据...")
    generated = preprocess_sample_from_json(
        json_file,
        gen_component_sdf=True,
        gen_cooling_sdf=True,
        gen_coords=True
    )
    
    print("   生成的文件:")
    for key, value in generated.items():
        if hasattr(value, 'shape'):
            print(f"     - {key}: {value.shape}, 范围=[{value.min():.3f}, {value.max():.3f}]")
    
    # 3. 可视化布局
    print("\n3. 可视化布局...")
    
    visualize_layout_from_json(
        json_file,
        save_path="example_output/layout_visualization.png",
        show_grid=True
    )
    print("   ✓ 布局可视化已保存到 example_output/layout_visualization.png")
    # except Exception as e:
    #     print(f"   ⚠ 可视化失败: {e}")
    
    # 4. 运行求解器
    print("\n4. 运行求解器...")
    try:
        result = solve_from_definition_file(
            json_file,
            output_dir="example_output/"
        )
        
        if result.success:
            print(f"   ✓ 求解成功")
            print(f"     - 最高温度: {result.max_temperature:.2f} K")
            print(f"     - 最低温度: {result.min_temperature:.2f} K")
            print(f"     - 平均温度: {result.average_temperature:.2f} K")
        else:
            print(f"   ✗ 求解失败: {result.message}")
    except Exception as e:
        print(f"   ⚠ 求解器失败: {e}")
    
    # 5. 可视化温度场
    print("\n5. 可视化温度场...")
    try:
        temp_file = Path("example_output/temperature.npy")
        if temp_file.exists():
            temp_field = np.load(temp_file)
            
            plt.figure(figsize=(12, 5))
            
            # 温度场
            plt.subplot(1, 2, 1)
            im = plt.imshow(temp_field, cmap='hot', origin='lower')
            plt.colorbar(im, label='Temperature (K)')
            plt.title('Temperature Field')
            plt.xlabel('X')
            plt.ylabel('Y')
            
            # SDF
            plt.subplot(1, 2, 2)
            sdf = generated['sdf']
            im = plt.imshow(sdf, cmap='RdBu_r', origin='lower')
            plt.colorbar(im, label='SDF (m)')
            plt.title('Component SDF')
            plt.xlabel('X')
            plt.ylabel('Y')
            
            plt.tight_layout()
            plt.savefig("example_output/temperature_and_sdf.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            print("   ✓ 温度场和SDF可视化已保存到 example_output/temperature_and_sdf.png")
        else:
            print("   ⚠ 温度场文件不存在")
    except Exception as e:
        print(f"   ⚠ 可视化失败: {e}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    
    # 显示生成的文件
    print("\n生成的文件:")
    output_dir = Path("example_output")
    for file in sorted(output_dir.glob("*.npy")):
        size = file.stat().st_size / 1024  # KB
        print(f"  - {file.name}: {size:.1f} KB")
    
    for file in sorted(output_dir.glob("*.png")):
        size = file.stat().st_size / 1024  # KB
        print(f"  - {file.name}: {size:.1f} KB")


if __name__ == "__main__":
    test_complete_workflow()
