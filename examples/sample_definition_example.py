#!/usr/bin/env python3
"""
样本定义格式使用示例

演示如何使用 SampleDefinition 类和相关工具函数。
"""

import sys
import os
from pathlib import Path

# 添加项目路径
example_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(example_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from simdrivesate.layout import SampleDefinition
from simdrivesate.utils import (
    load_sample_definition,
    save_sample_definition
)


def example_1_create_sample_definition():
    """示例1: 创建一个样本定义"""
    print("=" * 60)
    print("示例1: 创建样本定义")
    print("=" * 60)
    
    sample_def = SampleDefinition(
        sample_id=1,
        layout_domain=(1.5, 1.2),
        components=[
            {
                "id": 0,
                "shape": "rect",
                "center": [0.3, 0.4],
                "width": 0.2,
                "height": 0.15,
                "power": 45.5
            },
            {
                "id": 1,
                "shape": "circle",
                "center": [0.8, 0.6],
                "radius": 0.1,
                "power": 32.0
            }
        ],
        cooling_lines=[
            {
                "id": 0,
                "edge": "bottom",
                "endpoints": [[0.2, 0.0], [0.5, 0.0]],
                "temperature": 285.0
            }
        ],
        solver_config={
            "mesh_size": [256, 256],
            "boundary_temperature": 285.0,
            "thermal_conductivity": 2.5,
            "numerical_tolerance": 1e-8
        }
    )
    
    print(f"样本ID: {sample_def.sample_id}")
    print(f"布局域: {sample_def.layout_domain[0]:.2f}m × {sample_def.layout_domain[1]:.2f}m")
    print(f"元件数量: {len(sample_def.components)}")
    print(f"散热线数量: {len(sample_def.cooling_lines)}")
    print(f"边界温度: {sample_def.solver_config['boundary_temperature']:.2f} K")
    print(f"导热系数: {sample_def.solver_config['thermal_conductivity']:.2f} W/(m·K)")
    
    # 保存到文件
    output_dir = Path("./example_output")
    output_dir.mkdir(exist_ok=True)
    json_file = output_dir / "sample_definition.json"
    sample_def.to_json(str(json_file))
    print(f"\n✓ 已保存到: {json_file}")
    
    return sample_def


def example_2_load_and_validate():
    """示例2: 加载并验证样本定义"""
    print("\n" + "=" * 60)
    print("示例2: 加载并验证样本定义")
    print("=" * 60)
    
    json_file = "./example_output/sample_definition.json"
    
    if not Path(json_file).exists():
        print(f"文件不存在: {json_file}")
        print("请先运行示例1创建文件")
        return None
    
    # 加载
    sample_def = SampleDefinition.from_json(json_file)
    print(f"✓ 成功加载样本 {sample_def.sample_id}")
    print(f"  创建时间: {sample_def.created_at}")
    print(f"  格式版本: {sample_def.version}")
    
    # 验证
    is_valid, message = sample_def.validate()
    if is_valid:
        print(f"✓ 验证通过: {message}")
    else:
        print(f"✗ 验证失败: {message}")
    
    return sample_def


def example_3_access_data():
    """示例3: 访问样本定义中的数据"""
    print("\n" + "=" * 60)
    print("示例3: 访问样本数据")
    print("=" * 60)
    
    json_file = "./example_output/sample_definition.json"
    
    if not Path(json_file).exists():
        print(f"文件不存在: {json_file}")
        return
    
    sample_def = SampleDefinition.from_json(json_file)
    
    # 访问元件信息
    print("\n元件信息:")
    for comp in sample_def.components:
        print(f"  元件 {comp['id']}: {comp['shape']}, "
              f"中心=({comp['center'][0]:.2f}, {comp['center'][1]:.2f}), "
              f"功率={comp['power']:.1f}W")
    
    # 访问散热线信息
    print("\n散热线信息:")
    for line in sample_def.cooling_lines:
        p1, p2 = line['endpoints']
        print(f"  散热线 {line['id']}: {line['edge']} 边, "
              f"端点=({p1[0]:.2f}, {p1[1]:.2f})-({p2[0]:.2f}, {p2[1]:.2f}), "
              f"温度={line['temperature']:.1f}K")
    
    # 访问求解器配置
    print("\n求解器配置:")
    for key, value in sample_def.solver_config.items():
        print(f"  {key}: {value}")


def example_4_convert_to_dict():
    """示例4: 转换为字典"""
    print("\n" + "=" * 60)
    print("示例4: 转换为字典")
    print("=" * 60)
    
    json_file = "./example_output/sample_definition.json"
    
    if not Path(json_file).exists():
        print(f"文件不存在: {json_file}")
        return
    
    sample_def = SampleDefinition.from_json(json_file)
    
    # 转换为字典
    data_dict = sample_def.to_dict()
    
    print("字典键:")
    for key in data_dict.keys():
        print(f"  - {key}")
    
    print("\n可以用于进一步处理，例如:")
    print(f"  布局域宽度: {data_dict['layout_domain']['width']:.2f} m")
    print(f"  元件数量: {len(data_dict['components'])}")


def example_5_use_utility_functions():
    """示例5: 使用工具函数"""
    print("\n" + "=" * 60)
    print("示例5: 使用工具函数")
    print("=" * 60)
    
    sample_dir = "./example_output"
    
    # 使用 load_sample_definition
    print("\n使用 load_sample_definition:")
    sample_def = load_sample_definition(sample_dir)
    if sample_def:
        print(f"✓ 成功加载样本 {sample_def.sample_id}")
        
        # 直接调用 validate 方法
        print("\n直接验证样本:")
        is_valid, message = sample_def.validate()
        print(f"  结果: {'有效' if is_valid else '无效'}")
        print(f"  消息: {message}")
    else:
        print("✗ 加载失败")


def example_6_modify_and_save():
    """示例6: 修改并保存"""
    print("\n" + "=" * 60)
    print("示例6: 修改并保存")
    print("=" * 60)
    
    json_file = "./example_output/sample_definition.json"
    
    if not Path(json_file).exists():
        print(f"文件不存在: {json_file}")
        return
    
    # 加载
    sample_def = SampleDefinition.from_json(json_file)
    print(f"原边界温度: {sample_def.solver_config['boundary_temperature']:.2f} K")
    
    # 修改
    sample_def.solver_config['boundary_temperature'] = 290.0
    sample_def.solver_config['thermal_conductivity'] = 3.0
    
    print(f"新边界温度: {sample_def.solver_config['boundary_temperature']:.2f} K")
    print(f"新导热系数: {sample_def.solver_config['thermal_conductivity']:.2f} W/(m·K)")
    
    # 保存到新文件
    new_file = Path("./example_output/sample_definition_modified.json")
    sample_def.to_json(str(new_file))
    print(f"\n✓ 已保存到: {new_file}")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("样本定义格式使用示例")
    print("=" * 60)
    print()
    
    # 运行所有示例
    example_1_create_sample_definition()
    example_2_load_and_validate()
    example_3_access_data()
    example_4_convert_to_dict()
    example_5_use_utility_functions()
    example_6_modify_and_save()
    
    print("\n" + "=" * 60)
    print("所有示例完成！")
    print("=" * 60)
    print("\n查看生成的文件:")
    print("  - ./example_output/sample_definition.json")
    print("  - ./example_output/sample_definition_modified.json")
    print()


if __name__ == "__main__":
    main()

