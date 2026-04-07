# 数据增强指南

本指南介绍如何使用augmentation模块进行基于量纲分析的数据增强。

## 概述

augmentation模块基于物理量纲分析，通过保持导热率κ不变的约束条件，对样本进行物理上合理的变换，实现数据增强。

**核心特性:**
- 量纲分析保证物理一致性
- 导热率κ恒定（约束条件）
- 可选求解器验证
- 批量增强支持

## 快速开始

### 1. 验证单个样本变换

```bash
# 基本验证
python scripts/validate_dimensions.py \
    --sample ./samples/sample_0001 \
    --coefficients 0.1,0.2,0.3

# 验证并保存结果
python scripts/validate_dimensions.py \
    --sample ./samples/sample_0001 \
    --coefficients 0.1,0.2,0.3 \
    --output ./transformed_sample

# 使用求解器验证
python scripts/validate_dimensions.py \
    --sample ./samples/sample_0001 \
    --coefficients 0.1,0.2,0.3 \
    --solve-verify \
    --solver-module /path/to/solver.py
```

### 2. 批量数据增强

```bash
# 使用系数文件
python scripts/augment_dataset.py \
    --input ./base_samples \
    --output ./augmented_dataset \
    --coefficient-file ./coeffs.json

# 自动生成系数
python scripts/augment_dataset.py \
    --input ./base_samples \
    --output ./augmented_dataset \
    --n-coefficients 10 \
    --coeff-range -0.2,0.2
```

### 系数文件格式

```json
{
  "coefficients": [
    [0.1, 0.05, 0.08],
    [-0.05, 0.1, -0.03],
    [0.08, -0.06, 0.1]
  ]
}
```

## 物理原理

### 量纲分析

物理系统由4个基本量纲描述：
- M: 质量
- L: 长度
- t: 时间
- T: 温度

导热率κ的量纲：[M^1 L^2 t^-3 T^-1]

### 正交基变换

通过计算κ量纲约束的零空间，得到3个自由度的正交基。任意变换可表示为：

```
α = c1 * basis1 + c2 * basis2 + c3 * basis3
```

其中c1, c2, c3是系数。

### 缩放关系

基础物理量：
- 长度缩放：L_scale = exp(α_L)
- 温度缩放：T_scale = exp(α_T)
- 时间缩放：t_scale = exp(α_t)
- 质量缩放：M_scale = exp(α_M)

派生物理量：
- 面积：A_scale = L_scale²
- 功率：P_scale = M_scale × L_scale² / t_scale³
- 功率密度：ρ_scale = P_scale / A_scale

## Python API使用

### 完整变换流程

```python
from simdrivesate.augmentation import (
    define_dimensional_constraints,
    find_orthogonal_basis,
    calculate_alpha_vector,
    calculate_scaling_factors,
    transform_sample,
    validate_transformation
)
import numpy as np
import json

# 1. 生成正交基
kappa_dim = define_dimensional_constraints()
basis = find_orthogonal_basis(kappa_dim)

# 2. 选择系数并计算缩放
coefficients = [0.1, 0.2, 0.3]
alpha = calculate_alpha_vector(basis, coefficients)
scales = calculate_scaling_factors(alpha)

# 3. 加载原始数据
with open("sample_0001/sample_info.json") as f:
    original_config = json.load(f)
original_temp = np.load("sample_0001/temperature.npy")
original_heat = np.load("sample_0001/heat_source.npy")

# 4. 执行变换
scaled_config, scaled_temp, scaled_heat = transform_sample(
    original_config, original_temp, original_heat, scales
)

# 5. 验证
is_valid, msg = validate_transformation(
    original_config, scaled_config, scales
)
print(f"验证结果: {msg}")
```

### 批量增强

```python
from simdrivesate.augmentation import augment_dataset
from pathlib import Path

stats = augment_dataset(
    input_root=Path("./base_samples"),
    output_root=Path("./augmented"),
    coefficient_groups=[
        [0.1, 0.05, 0.08],
        [-0.05, 0.1, -0.03],
        [0.08, -0.06, 0.1]
    ],
    validate=True
)

print(f"成功增强: {stats['successful_augmentations']}")
print(f"失败增强: {stats['failed_augmentations']}")
```

## 系数选择策略

### 1. 小幅度变换（推荐）

```python
# 系数范围：[-0.2, 0.2]
# 适用于生成略有变化的样本
coefficients = [
    [0.1, 0.05, 0.08],
    [-0.05, 0.1, -0.03],
    [0.08, -0.06, 0.1]
]
```

**效果:**
- 长度缩放：~0.8-1.2倍
- 温度缩放：~0.9-1.1倍
- 物理上合理

### 2. 中等变换

```python
# 系数范围：[-0.5, 0.5]
coefficients = [
    [0.3, 0.2, 0.4],
    [-0.2, 0.3, -0.1]
]
```

### 3. 随机生成

```python
from simdrivesate.augmentation import generate_coefficient_grid

# 随机采样
coeffs = generate_coefficient_grid(
    n_samples=20,
    coeff_range=(-0.2, 0.2),
    method="random"
)

# 网格采样
coeffs = generate_coefficient_grid(
    n_samples=27,  # 3×3×3
    coeff_range=(-0.3, 0.3),
    method="grid"
)
```

## 验证策略

### 理论验证（快速）

```python
from simdrivesate.augmentation import validate_transformation

is_valid, msg = validate_transformation(
    original_config, scaled_config, scales
)
```

**检查项:**
- 导热率κ = 1（约束）
- 布局域正确缩放
- 边界温度正确缩放
- 元件功率正确缩放

### 求解器验证（精确）

```python
from simdrivesate.augmentation import solve_and_compare

solved_temp, residual_stats = solve_and_compare(
    scaled_config,
    scaled_theory_temp,
    solver_module="/path/to/solver.py"
)

if residual_stats:
    print(f"RMSE: {residual_stats['rmse']:.4f}")
    print(f"MAE: {residual_stats['mae']:.4f}")
```

**注意:** 需要FEniCS求解器支持

## 应用场景

### 1. 数据集扩充

从100个基础样本生成1000个变体：

```bash
python scripts/augment_dataset.py \
    --input ./base_100 \
    --output ./augmented_1000 \
    --n-coefficients 10 \
    --coeff-range -0.15,0.15
```

### 2. 验证模型鲁棒性

测试模型对物理参数变化的敏感度：

```python
# 生成小幅度变换的测试集
test_coeffs = generate_coefficient_grid(
    n_samples=5, coeff_range=(-0.1, 0.1)
)

augment_dataset(
    input_root="./test_samples",
    output_root="./robustness_test",
    coefficient_groups=test_coeffs
)
```

### 3. 物理一致性检查

验证数据生成流程是否满足量纲约束：

```bash
# 对每个样本验证
for sample in samples:
    python scripts/validate_dimensions.py \
        --sample $sample \
        --coefficients 0,0,0 \
        --solve-verify
```

## 输出说明

### 变换后的样本结构

```
augmented_sample/
├── sample_info.json          # 缩放后的配置
├── temperature.npy           # 缩放后的温度场
├── heat_source.npy           # 缩放后的热源矩阵
└── transform_info.json       # 变换信息（可选）
```

### 增强统计信息

```json
{
  "total_samples": 100,
  "total_coefficients": 10,
  "successful_augmentations": 950,
  "failed_augmentations": 50,
  "results": [
    {
      "coefficients": [0.1, 0.2, 0.3],
      "output_dir": "./augmented/sample_0001_coeff_0.100_0.200_0.300",
      "success": true
    }
  ]
}
```

## 最佳实践

1. **从小系数开始:** 先用小范围系数（±0.1）测试

2. **验证少量样本:** 先用求解器验证几个样本确保正确性

3. **批量前检查:** 使用`validate_dimensions.py`检查单个样本

4. **过滤无效变换:** 使用`filter_valid_transforms()`过滤不合理的结果

5. **记录系数:** 保存使用的系数组以便复现

## 故障排查

**Q: 验证失败"导热率约束失效"**
A: 数值精度问题，检查α向量计算

**Q: 变换后温度/尺寸超出合理范围**
A: 系数过大，减小系数范围

**Q: 求解器验证失败**
A: 检查求解器路径和依赖，可跳过求解验证

**Q: 批量增强部分失败**
A: 查看`augmentation_stats.json`了解失败原因

## 更多资源

- [API文档](../simdrivesate/augmentation/)
- [验证脚本](../scripts/validate_dimensions.py)
- [增强脚本](../scripts/augment_dataset.py)
- [分析指南](./ANALYSIS_GUIDE.md)


