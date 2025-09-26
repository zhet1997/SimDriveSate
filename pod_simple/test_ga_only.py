#!/usr/bin/env python3
"""
测试只使用GA重构的API示例脚本
"""

from api_examples import example_inverse_reconstruction, check_model_files

def test_ga_only():
    """测试只使用GA重构的功能"""
    print("=== 测试GA重构功能 ===\n")
    
    # 检查模型文件
    model_path, scaler_path = check_model_files()
    if model_path is None:
        print("❌ 找不到模型文件，无法测试")
        return
    
    print(f"使用模型: {model_path}")
    if scaler_path:
        print(f"使用标准化器: {scaler_path}")
    
    # 运行GA重构示例
    print("\n运行GA重构示例...")
    result = example_inverse_reconstruction()
    
    if result is not None:
        print(f"\n✓ GA重构测试成功！")
        print(f"  返回温度场形状: {result.shape}")
        print(f"  温度范围: [{result.min():.2f}, {result.max():.2f}]")
    else:
        print("\n❌ GA重构测试失败")

if __name__ == "__main__":
    test_ga_only()
