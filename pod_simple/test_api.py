#!/usr/bin/env python3
"""
POD温度场预测与重构API测试脚本
测试正问题预测和反问题重构的API函数
"""

import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
import os
from datetime import datetime

from api_interface import predict_temperature_from_json, reconstruct_temperature_from_measurements


def create_test_components_data():
    """创建测试用的组件数据"""
    print("创建测试组件数据...")
    
    # 创建一个包含多个样本的测试数据
    test_components = []
    
    # 样本1：简单布局
    sample1 = [
        {
            'shape': 'rect',
            'power': 6000,
            'center': [64, 64],
            'width': 0.01,
            'height': 0.01,
            'node_position': [64, 64]
        },
        {
            'shape': 'circle',
            'power': 4000,
            'center': [192, 64],
            'radius': 0.008,
            'node_position': [192, 64]
        },
        {
            'shape': 'capsule',
            'power': 8000,
            'center': [128, 192],
            'length': 0.02,
            'width': 0.012,
            'node_position': [128, 192]
        }
    ]
    
    # 样本2：密集布局
    sample2 = [
        {
            'shape': 'rect',
            'power': 5000,
            'center': [80, 80],
            'width': 0.015,
            'height': 0.012,
            'node_position': [80, 80]
        },
        {
            'shape': 'rect',
            'power': 7000,
            'center': [176, 80],
            'width': 0.018,
            'height': 0.015,
            'node_position': [176, 80]
        },
        {
            'shape': 'circle',
            'power': 4500,
            'center': [80, 176],
            'radius': 0.01,
            'node_position': [80, 176]
        },
        {
            'shape': 'circle',
            'power': 5500,
            'center': [176, 176],
            'radius': 0.012,
            'node_position': [176, 176]
        },
        {
            'shape': 'capsule',
            'power': 6500,
            'center': [128, 128],
            'length': 0.025,
            'width': 0.01,
            'node_position': [128, 128]
        }
    ]
    
    # 样本3：高功率布局
    sample3 = [
        {
            'shape': 'rect',
            'power': 9000,
            'center': [100, 100],
            'width': 0.02,
            'height': 0.02,
            'node_position': [100, 100]
        },
        {
            'shape': 'circle',
            'power': 10000,
            'center': [156, 156],
            'radius': 0.015,
            'node_position': [156, 156]
        }
    ]
    
    test_components = [sample1, sample2, sample3]
    
    # 保存为JSON文件
    test_json_path = "test_components.json"
    with open(test_json_path, 'w', encoding='utf-8') as f:
        json.dump(test_components, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 测试组件数据已保存: {test_json_path}")
    print(f"  样本数量: {len(test_components)}")
    for i, sample in enumerate(test_components):
        print(f"  样本{i+1}: {len(sample)}个组件")
    
    return test_components, test_json_path


def test_forward_prediction(model_path, scaler_path=None):
    """测试正问题预测API"""
    print("\n" + "="*50)
    print("测试正问题预测API")
    print("="*50)
    
    # 创建测试数据
    test_components, test_json_path = create_test_components_data()
    
    try:
        # 测试1：从JSON文件预测
        print("\n1. 从JSON文件预测温度场...")
        temp_fields = predict_temperature_from_json(
            test_json_path, 
            model_path, 
            scaler_path
        )
        
        print(f"✓ 正问题预测成功！")
        print(f"  预测结果形状: {temp_fields.shape}")
        print(f"  温度范围: [{temp_fields.min():.2f}, {temp_fields.max():.2f}]")
        
        # 测试2：从组件数据直接预测（带系数）
        print("\n2. 直接从组件数据预测（返回POD系数）...")
        temp_fields_2, coeffs = predict_temperature_from_json(
            test_components[:2],  # 只用前两个样本
            model_path,
            scaler_path,
            return_coefficients=True
        )
        
        print(f"✓ 带系数预测成功！")
        print(f"  温度场形状: {temp_fields_2.shape}")
        print(f"  POD系数形状: {coeffs.shape}")
        print(f"  POD系数范围: [{coeffs.min():.3f}, {coeffs.max():.3f}]")
        
        # 可视化结果
        print("\n3. 可视化预测结果...")
        visualize_prediction_results(temp_fields, test_components)
        
        return temp_fields, test_components
        
    except Exception as e:
        print(f"❌ 正问题预测测试失败: {e}")
        return None, None
    
    finally:
        # 清理测试文件
        if os.path.exists(test_json_path):
            os.remove(test_json_path)


def test_inverse_reconstruction(model_path, true_temp_field=None):
    """测试反问题重构API"""
    print("\n" + "="*50)
    print("测试反问题重构API")
    print("="*50)
    
    # 创建模拟测点数据
    print("\n1. 创建模拟测点数据...")
    
    # 生成测点位置
    np.random.seed(42)
    n_points = 15
    measurement_points = []
    for _ in range(n_points):
        x = np.random.randint(20, 236)  # 避免边界
        y = np.random.randint(20, 236)
        measurement_points.append((float(x), float(y)))
    
    # 生成模拟温度值（如果有真实温度场就从中采样）
    if true_temp_field is not None:
        print("  从真实温度场采样测点温度...")
        temperature_values = []
        for x, y in measurement_points:
            temp = true_temp_field[int(y), int(x)]
            temperature_values.append(float(temp))
    else:
        print("  生成模拟温度值...")
        # 模拟温度分布：中心热，向边缘递减
        temperature_values = []
        for x, y in measurement_points:
            # 距离中心的距离
            dist_from_center = np.sqrt((x - 128)**2 + (y - 128)**2)
            # 模拟温度：中心高温，向外递减，加噪声
            base_temp = 350 - dist_from_center * 0.5
            noise = np.random.normal(0, 2)
            temperature_values.append(base_temp + noise)
    
    print(f"  测点数量: {len(measurement_points)}")
    print(f"  温度范围: [{min(temperature_values):.2f}, {max(temperature_values):.2f}]")
    print(f"  前5个测点: {measurement_points[:5]}")
    print(f"  对应温度: {[f'{t:.1f}' for t in temperature_values[:5]]}")
    
    try:
        # 测试1：最小二乘重构
        print("\n2. 最小二乘重构...")
        temp_field_lstsq, coeffs_lstsq, metrics_lstsq = reconstruct_temperature_from_measurements(
            measurement_points,
            temperature_values,
            model_path,
            method='lstsq'
        )
        
        print(f"✓ 最小二乘重构成功！")
        print(f"  重构结果形状: {temp_field_lstsq.shape}")
        print(f"  测点平均误差: {metrics_lstsq['point_mae']:.4f}")
        print(f"  测点相关系数: {metrics_lstsq['point_correlation']:.4f}")
        
        # 测试2：GA重构（简化参数以减少运行时间）
        print("\n3. 遗传算法重构...")
        temp_field_ga, coeffs_ga, metrics_ga = reconstruct_temperature_from_measurements(
            measurement_points,
            temperature_values,
            model_path,
            method='ga',
            pop_size=30,     # 较小的种群
            n_generations=20  # 较少的代数
        )
        
        print(f"✓ GA重构成功！")
        print(f"  重构结果形状: {temp_field_ga.shape}")
        print(f"  测点平均误差: {metrics_ga['point_mae']:.4f}")
        print(f"  测点相关系数: {metrics_ga['point_correlation']:.4f}")
        
        # 方法对比
        print(f"\n4. 方法对比:")
        print(f"  最小二乘 - 测点MAE: {metrics_lstsq['point_mae']:.4f}")
        print(f"  遗传算法 - 测点MAE: {metrics_ga['point_mae']:.4f}")
        
        if metrics_ga['point_mae'] < metrics_lstsq['point_mae']:
            print("  → GA方法在此案例中表现更好")
        else:
            print("  → 最小二乘方法在此案例中表现更好")
        
        # 可视化结果
        print("\n5. 可视化重构结果...")
        visualize_reconstruction_results(
            temp_field_lstsq, temp_field_ga, 
            measurement_points, temperature_values,
            true_temp_field
        )
        
        return temp_field_lstsq, temp_field_ga, measurement_points, temperature_values
        
    except Exception as e:
        print(f"❌ 反问题重构测试失败: {e}")
        return None, None, None, None


def visualize_prediction_results(temp_fields, components_data):
    """可视化正问题预测结果"""
    n_samples = len(temp_fields)
    fig, axes = plt.subplots(1, min(3, n_samples), figsize=(15, 5))
    
    if n_samples == 1:
        axes = [axes]
    
    for i in range(min(3, n_samples)):
        im = axes[i].imshow(temp_fields[i], cmap='viridis', origin='lower')
        axes[i].set_title(f'Predicted Temperature Field {i+1}')
        
        # 标注组件位置
        for comp in components_data[i]:
            x, y = comp['center']
            axes[i].plot(x, y, 'ro', markersize=8, alpha=0.7)
            axes[i].text(x+5, y+5, f"{comp['power']}W", 
                        color='white', fontsize=8, fontweight='bold')
        
        plt.colorbar(im, ax=axes[i], label='Temperature')
    
    plt.tight_layout()
    save_path = 'test_prediction_results.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  预测结果可视化已保存: {save_path}")


def visualize_reconstruction_results(temp_lstsq, temp_ga, measurement_points, 
                                   temperature_values, true_temp=None):
    """可视化反问题重构结果"""
    n_plots = 3 if true_temp is None else 4
    fig, axes = plt.subplots(1, n_plots, figsize=(18, 5))
    
    # 温度范围
    all_temps = [temp_lstsq, temp_ga]
    if true_temp is not None:
        all_temps.append(true_temp)
    
    vmin = min(temp.min() for temp in all_temps)
    vmax = max(temp.max() for temp in all_temps)
    
    plot_idx = 0
    
    # 真实温度场（如果有）
    if true_temp is not None:
        im = axes[plot_idx].imshow(true_temp, cmap='viridis', vmin=vmin, vmax=vmax, origin='lower')
        axes[plot_idx].set_title('True Temperature Field')
        
        # 标注测点
        x_coords = [p[0] for p in measurement_points]
        y_coords = [p[1] for p in measurement_points]
        axes[plot_idx].scatter(x_coords, y_coords, c='red', s=50, marker='o', 
                              edgecolor='white', linewidth=2)
        
        plt.colorbar(im, ax=axes[plot_idx], label='Temperature')
        plot_idx += 1
    
    # 最小二乘重构
    im1 = axes[plot_idx].imshow(temp_lstsq, cmap='viridis', vmin=vmin, vmax=vmax, origin='lower')
    axes[plot_idx].set_title('LeastSquares Reconstruction')
    
    # 标注测点
    x_coords = [p[0] for p in measurement_points]
    y_coords = [p[1] for p in measurement_points]
    axes[plot_idx].scatter(x_coords, y_coords, c='red', s=50, marker='o',
                          edgecolor='white', linewidth=2)
    
    plt.colorbar(im1, ax=axes[plot_idx], label='Temperature')
    plot_idx += 1
    
    # GA重构
    im2 = axes[plot_idx].imshow(temp_ga, cmap='viridis', vmin=vmin, vmax=vmax, origin='lower')
    axes[plot_idx].set_title('GA Reconstruction')
    axes[plot_idx].scatter(x_coords, y_coords, c='red', s=50, marker='o',
                          edgecolor='white', linewidth=2)
    plt.colorbar(im2, ax=axes[plot_idx], label='Temperature')
    plot_idx += 1
    
    # 误差分布（最小二乘 vs GA）
    error_diff = np.abs(temp_lstsq - temp_ga)
    im3 = axes[plot_idx].imshow(error_diff, cmap='Reds', origin='lower')
    axes[plot_idx].set_title('|LeastSquares - GA| Error')
    plt.colorbar(im3, ax=axes[plot_idx], label='Error Magnitude')
    
    plt.tight_layout()
    save_path = 'test_reconstruction_results.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  重构结果可视化已保存: {save_path}")


def main():
    """主测试函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='POD API测试脚本')
    parser.add_argument('--model_path', type=str, required=True,
                       help='POD模型路径')
    parser.add_argument('--scaler_path', type=str,
                       help='标准化器路径（可选）')
    parser.add_argument('--test_forward', action='store_true',
                       help='测试正问题预测')
    parser.add_argument('--test_inverse', action='store_true',
                       help='测试反问题重构')
    
    args = parser.parse_args()
    
    if not args.test_forward and not args.test_inverse:
        # 默认测试两个功能
        args.test_forward = True
        args.test_inverse = True
    
    print("POD温度场预测与重构API测试")
    print("=" * 50)
    print(f"模型路径: {args.model_path}")
    if args.scaler_path:
        print(f"标准化器路径: {args.scaler_path}")
    print(f"测试正问题: {args.test_forward}")
    print(f"测试反问题: {args.test_inverse}")
    
    # 检查模型文件
    if not Path(args.model_path).exists():
        print(f"❌ 模型文件不存在: {args.model_path}")
        print("请先运行 train.py 训练模型")
        return
    
    temp_fields = None
    components_data = None
    
    # 测试正问题预测
    if args.test_forward:
        temp_fields, components_data = test_forward_prediction(
            args.model_path, args.scaler_path
        )
    
    # 测试反问题重构
    if args.test_inverse:
        # 如果有正问题的结果，用第一个样本作为"真实"温度场
        true_temp = temp_fields[0] if temp_fields is not None else None
        
        test_inverse_reconstruction(args.model_path, true_temp)
    
    print("\n" + "="*50)
    print("API测试完成！")
    print("\n生成的文件:")
    for filename in ['test_prediction_results.png', 'test_reconstruction_results.png']:
        if os.path.exists(filename):
            print(f"  {filename}")
    
    print("\n使用说明:")
    print("1. 正问题API: predict_temperature_from_json()")
    print("   - 输入: JSON组件数据")
    print("   - 输出: 温度场预测")
    print("2. 反问题API: reconstruct_temperature_from_measurements()")
    print("   - 输入: 测点位置和温度值")
    print("   - 输出: 完整温度场重构")


if __name__ == "__main__":
    main()
