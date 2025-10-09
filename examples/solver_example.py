"""
求解器模块使用示例

展示如何使用温度场求解器进行热传导方程的数值求解
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from simdrivesate.solver import (
    SolverConfig, HeatSource, BoundaryCondition, TemperatureFieldSolver
)


def example_basic_solver():
    """示例1：基本求解器使用"""
    print("="*60)
    print("示例1：基本温度场求解")
    print("="*60)
    
    # 1. 创建求解器配置
    config = SolverConfig(
        layout_domain=(0.1, 0.08),  # 10cm x 8cm 布局域
        mesh_size=(64, 64),         # 64x64 网格
        boundary_temperature=298.0,  # 边界温度 298K (25°C)
        thermal_conductivity=1.0,    # 导热系数 1.0 W/(m·K)
        tolerance=1e-8
    )
    
    print("求解器配置：")
    print(f"  布局域尺寸: {config.layout_domain[0]}m x {config.layout_domain[1]}m")
    print(f"  网格尺寸: {config.mesh_size[0]} x {config.mesh_size[1]}")
    print(f"  边界温度: {config.boundary_temperature}K")
    print(f"  导热系数: {config.thermal_conductivity} W/(m·K)")
    
    # 2. 创建热源
    heat_sources = [
        HeatSource(
            id=0,
            shape="rect",
            center=(0.05, 0.04),
            power=1000.0,
            width=0.02,
            height=0.01
        ),
        HeatSource(
            id=1,
            shape="circle",
            center=(0.08, 0.06),
            power=800.0,
            radius=0.005
        )
    ]
    
    print(f"\n定义的热源：")
    for source in heat_sources:
        print(f"  热源{source.id}: 形状={source.shape}, 功率={source.power}W, 中心=({source.center[0]:.3f}m, {source.center[1]:.3f}m)")
    
    # 3. 创建求解器并求解
    solver = TemperatureFieldSolver(config)
    result = solver.solve(heat_sources)
    
    print(f"\n求解结果：")
    print(f"  状态: {'✓ 成功' if result.success else '✗ 失败'}")
    print(f"  消息: {result.message}")
    
    if result.success:
        print(f"  最高温度: {result.max_temperature:.2f}K")
        print(f"  最低温度: {result.min_temperature:.2f}K")
        print(f"  平均温度: {result.average_temperature:.2f}K")
        print(f"  温度范围: {result.max_temperature - result.min_temperature:.2f}K")
    
    return result


def example_mixed_heat_sources():
    """示例2：混合形状热源"""
    print("\n" + "="*60)
    print("示例2：混合形状热源求解")
    print("="*60)
    
    config = SolverConfig(
        layout_domain=(0.1, 0.08),
        mesh_size=(64, 64),
        boundary_temperature=298.0,
        thermal_conductivity=1.0
    )
    
    # 创建多种形状的热源
    heat_sources = [
        # 矩形热源
        HeatSource(id=0, shape="rect", center=(0.03, 0.03), power=1000.0, width=0.015, height=0.01),
        
        # 圆形热源
        HeatSource(id=1, shape="circle", center=(0.07, 0.05), power=800.0, radius=0.006),
        
        # 横向胶囊热源
        HeatSource(id=2, shape="capsule", center=(0.05, 0.06), power=1200.0, length=0.025, width=0.008, rotation=0),
        
        # 纵向胶囊热源
        HeatSource(id=3, shape="capsule", center=(0.08, 0.02), power=900.0, length=0.02, width=0.006, rotation=90)
    ]
    
    print("混合形状热源：")
    for source in heat_sources:
        shape_desc = f"{source.shape}"
        if source.shape == "capsule":
            rotation_desc = "横向" if source.rotation == 0 else "纵向"
            shape_desc += f"({rotation_desc})"
        print(f"  热源{source.id}: {shape_desc}, 功率={source.power}W")
    
    solver = TemperatureFieldSolver(config)
    result = solver.solve(heat_sources)
    
    if result.success:
        print(f"\n求解成功！")
        print(f"  最高温度: {result.max_temperature:.2f}K")
        print(f"  最低温度: {result.min_temperature:.2f}K")
        print(f"  平均温度: {result.average_temperature:.2f}K")
        
        # 获取最高温度位置
        max_loc = solver.get_max_temperature_location()
        print(f"  最高温度位置: ({max_loc[0]:.3f}m, {max_loc[1]:.3f}m)")
    
    return result


def example_with_boundary_conditions():
    """示例3：带边界条件的求解"""
    print("\n" + "="*60)
    print("示例3：带边界条件的求解")
    print("="*60)
    
    config = SolverConfig(
        layout_domain=(0.1, 0.08),
        mesh_size=(64, 64),
        boundary_temperature=298.0,
        thermal_conductivity=1.0
    )
    
    # 设置边界条件（散热边界）
    boundary_conditions = [
        BoundaryCondition(
            endpoints=((0.0, 0.0), (0.1, 0.0)),  # 底部边界
            temperature=298.0
        ),
        BoundaryCondition(
            endpoints=((0.0, 0.08), (0.1, 0.08)),  # 顶部边界
            temperature=298.0
        )
    ]
    
    print("边界条件：")
    for i, bc in enumerate(boundary_conditions):
        print(f"  边界{i}: 端点={bc.endpoints}, 温度={bc.temperature}K")
    
    heat_sources = [
        HeatSource(
            id=0,
            shape="rect",
            center=(0.05, 0.04),
            power=1500.0,
            width=0.02,
            height=0.015
        )
    ]
    
    solver = TemperatureFieldSolver(config)
    solver.set_boundary_conditions(boundary_conditions)
    result = solver.solve(heat_sources)
    
    if result.success:
        print(f"\n求解成功！")
        print(f"  最高温度: {result.max_temperature:.2f}K")
        print(f"  最低温度: {result.min_temperature:.2f}K")
        print(f"  平均温度: {result.average_temperature:.2f}K")
    
    return result


def example_different_materials():
    """示例4：不同材料的导热系数"""
    print("\n" + "="*60)
    print("示例4：不同材料的导热系数对比")
    print("="*60)
    
    # 不同材料的导热系数 (W/(m·K))
    materials = {
        "空气": 0.026,
        "塑料": 0.2,
        "玻璃": 1.0,
        "铝": 205.0,
        "铜": 401.0
    }
    
    heat_sources = [
        HeatSource(
            id=0,
            shape="rect",
            center=(0.05, 0.04),
            power=1000.0,
            width=0.02,
            height=0.01
        )
    ]
    
    results = {}
    
    for material, kappa in materials.items():
        print(f"\n测试材料: {material} (导热系数: {kappa} W/(m·K))")
        
        config = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(32, 32),  # 使用较小网格以加快计算
            boundary_temperature=298.0,
            thermal_conductivity=kappa
        )
        
        solver = TemperatureFieldSolver(config)
        result = solver.solve(heat_sources)
        
        if result.success:
            results[material] = result.max_temperature
            print(f"  最高温度: {result.max_temperature:.2f}K")
        else:
            print(f"  求解失败: {result.message}")
    
    print(f"\n材料导热系数对比：")
    print("材料    导热系数(W/(m·K))  最高温度(K)")
    print("-" * 45)
    for material, kappa in materials.items():
        if material in results:
            print(f"{material:8s} {kappa:12.1f} {results[material]:12.2f}")


def example_json_interface():
    """示例5：JSON接口使用"""
    print("\n" + "="*60)
    print("示例5：JSON接口使用")
    print("="*60)
    
    # 从JSON文件加载配置
    config_path = "configs/solver_config.json"
    if os.path.exists(config_path):
        config = SolverConfig.from_json(config_path)
        print(f"从 {config_path} 加载配置成功")
    else:
        config = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(64, 64),
            boundary_temperature=298.0,
            thermal_conductivity=1.0
        )
        print("使用默认配置")
    
    heat_sources = [
        HeatSource(
            id=0,
            shape="rect",
            center=(0.05, 0.04),
            power=1000.0,
            width=0.02,
            height=0.01
        )
    ]
    
    solver = TemperatureFieldSolver(config)
    result = solver.solve(heat_sources)
    
    if result.success:
        print("求解成功！")
        
        # 保存结果到JSON
        result_path = "solver_result.json"
        result.to_json(result_path)
        print(f"结果已保存到: {result_path}")
        
        # 从JSON加载结果
        loaded_result = TemperatureFieldSolver.load_result(result_path)
        print(f"从JSON加载结果成功: 最高温度={loaded_result.max_temperature:.2f}K")
        
        # 清理临时文件
        if os.path.exists(result_path):
            os.remove(result_path)
            print("临时文件已清理")


def main():
    """主函数"""
    print("SimDriveSate 求解器模块使用示例")
    print("="*60)
    
    try:
        # 运行所有示例
        example_basic_solver()
        example_mixed_heat_sources()
        example_with_boundary_conditions()
        example_different_materials()
        example_json_interface()
        
        print("\n" + "="*60)
        print("所有示例运行完成！")
        print("="*60)
        
    except Exception as e:
        print(f"示例运行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
