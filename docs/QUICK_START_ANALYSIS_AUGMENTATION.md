# Analysis和Augmentation快速启动指南

## 快速导航

- **[数据集分析](#数据集分析)** - t-SNE对比可视化
- **[量纲验证](#量纲变换验证)** - 验证单个样本
- **[数据增强](#批量数据增强)** - 批量生成变体
- **[Python API](#python-api使用)** - 编程接口

---

## 数据集分析

### 对比两个数据集

```bash
python scripts/analyze_dataset.py \
    --dataset1 ./dataset_v1 \
    --dataset2 ./dataset_v2 \
    --output ./analysis_results
```

**输出：**
- `tsne_comparison_perplexity_30.png` - t-SNE可视化
- `tsne_stats_perplexity_30.csv` - 统计信息
- `sample_count_comparison.png` - 样本数对比

### 高级选项

```bash
# 多个perplexity值
python scripts/analyze_dataset.py \
    --dataset1 ./old \
    --dataset2 ./new \
    --output ./results \
    --perplexity 30,50,100

# 自定义名称
python scripts/analyze_dataset.py \
    --dataset1 ./data1 \
    --dataset2 ./data2 \
    --output ./results \
    --name1 "原始数据" \
    --name2 "增强数据"

# 不使用PCA（更慢但更精确）
python scripts/analyze_dataset.py \
    --dataset1 ./data1 \
    --dataset2 ./data2 \
    --output ./results \
    --no-pca
```

---

## 量纲变换验证

### 验证单个样本

```bash
# 基本验证
python scripts/validate_dimensions.py \
    --sample ./samples/sample_0001 \
    --coefficients 0.1,0.2,0.3
```

### 验证并保存结果

```bash
python scripts/validate_dimensions.py \
    --sample ./samples/sample_0001 \
    --coefficients 0.1,0.2,0.3 \
    --output ./transformed_sample
```

**输出：**
- `sample_info.json` - 缩放后的配置
- `temperature.npy` - 缩放后的温度场
- `heat_source.npy` - 缩放后的热源
- `transform_info.json` - 变换信息

### 使用求解器验证

```bash
python scripts/validate_dimensions.py \
    --sample ./samples/sample_0001 \
    --coefficients 0.1,0.2,0.3 \
    --solve-verify \
    --solver-module /path/to/solver.py \
    --verbose
```

---

## 批量数据增强

### 方式1：使用系数文件

**创建系数文件 `coeffs.json`：**
```json
{
  "coefficients": [
    [0.1, 0.05, 0.08],
    [-0.05, 0.1, -0.03],
    [0.08, -0.06, 0.1],
    [-0.1, -0.08, 0.05],
    [0.03, 0.12, -0.07]
  ]
}
```

**执行增强：**
```bash
python scripts/augment_dataset.py \
    --input ./base_samples \
    --output ./augmented_dataset \
    --coefficient-file ./coeffs.json
```

### 方式2：自动生成系数

```bash
# 随机生成10组系数
python scripts/augment_dataset.py \
    --input ./base_samples \
    --output ./augmented_dataset \
    --n-coefficients 10 \
    --coeff-range -0.2,0.2

# 网格采样27组系数（3×3×3）
python scripts/augment_dataset.py \
    --input ./base_samples \
    --output ./augmented_dataset \
    --n-coefficients 27 \
    --coeff-range -0.3,0.3 \
    --generation-method grid
```

### 限制样本数量

```bash
# 仅处理前100个样本
python scripts/augment_dataset.py \
    --input ./base_samples \
    --output ./augmented \
    --n-coefficients 5 \
    --max-samples 100
```

**输出：**
- 增强后的样本目录：`sample_XXXX_coeff_X.XXX_X.XXX_X.XXX/`
- 统计信息：`augmentation_stats.json`

---

## Python API使用

### 数据集分析

```python
from pathlib import Path
from simdrivesate.analysis import (
    compare_datasets_tsne,
    plot_tsne_comparison
)

# 执行t-SNE分析
result = compare_datasets_tsne(
    dataset1_root=Path("./dataset1"),
    dataset2_root=Path("./dataset2"),
    perplexity=30,
    use_pca=True
)

# 可视化
plot_tsne_comparison(
    features_tsne=result['features_tsne'],
    labels=result['labels'],
    save_path="./tsne_result.png"
)

print(f"数据集1: {result['dataset1_count']} 个样本")
print(f"数据集2: {result['dataset2_count']} 个样本")
```

### 量纲变换

```python
import numpy as np
import json
from simdrivesate.augmentation import (
    define_dimensional_constraints,
    find_orthogonal_basis,
    calculate_alpha_vector,
    calculate_scaling_factors,
    transform_sample,
    validate_transformation
)

# 1. 计算正交基
kappa_dim = define_dimensional_constraints()
basis = find_orthogonal_basis(kappa_dim)

# 2. 计算缩放系数
coefficients = [0.1, 0.2, 0.3]
alpha = calculate_alpha_vector(basis, coefficients)
scales = calculate_scaling_factors(alpha)

print(f"长度缩放: {scales['length']:.4f}")
print(f"温度缩放: {scales['temperature']:.4f}")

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
print(f"验证: {msg}")

# 6. 保存
np.save("transformed/temperature.npy", scaled_temp)
np.save("transformed/heat_source.npy", scaled_heat)
with open("transformed/sample_info.json", 'w') as f:
    json.dump(scaled_config, f, indent=2)
```

### 批量增强

```python
from pathlib import Path
from simdrivesate.augmentation import (
    augment_dataset,
    generate_coefficient_grid
)

# 生成系数
coeffs = generate_coefficient_grid(
    n_samples=20,
    coeff_range=(-0.2, 0.2),
    method="random"
)

# 批量增强
stats = augment_dataset(
    input_root=Path("./base_samples"),
    output_root=Path("./augmented"),
    coefficient_groups=coeffs,
    validate=True
)

print(f"成功: {stats['successful_augmentations']}")
print(f"失败: {stats['failed_augmentations']}")
```

---

## 典型工作流

### 场景1：验证数据增强效果

```bash
# 1. 对基础样本进行增强
python scripts/augment_dataset.py \
    --input ./base_100 \
    --output ./augmented_1000 \
    --n-coefficients 10

# 2. 分析原始vs增强数据集
python scripts/analyze_dataset.py \
    --dataset1 ./base_100 \
    --dataset2 ./augmented_1000 \
    --output ./validation \
    --name1 "基础" \
    --name2 "增强"
```

### 场景2：小幅度数据增强

```bash
# 生成小幅度变换（系数范围±0.1）
python scripts/augment_dataset.py \
    --input ./samples \
    --output ./slight_variations \
    --n-coefficients 5 \
    --coeff-range -0.1,0.1
```

### 场景3：验证物理一致性

```bash
# 对每个样本验证量纲约束
for i in {0001..0010}; do
    python scripts/validate_dimensions.py \
        --sample ./samples/sample_$i \
        --coefficients 0,0,0 \
        --verbose
done
```

---

## 常用系数组合

### 小幅度变换（推荐）
```
系数范围：[-0.2, 0.2]
效果：长度×0.8-1.2，温度×0.9-1.1
```

### 中等变换
```
系数范围：[-0.5, 0.5]
效果：更大的变化范围
```

### 保守变换
```
系数范围：[-0.1, 0.1]
效果：细微变化，适合测试
```

---

## 输出文件说明

### t-SNE分析输出

```
analysis_results/
├── tsne_comparison_perplexity_30.png   # 散点图
├── tsne_stats_perplexity_30.csv        # 统计CSV
└── sample_count_comparison.png         # 数量对比
```

### 量纲变换输出

```
transformed_sample/
├── sample_info.json         # 缩放配置
├── temperature.npy          # 温度场
├── heat_source.npy          # 热源
└── transform_info.json      # 变换信息（可选）
```

### 批量增强输出

```
augmented_dataset/
├── sample_0001_coeff_0.100_0.200_0.300/
│   ├── sample_info.json
│   ├── temperature.npy
│   └── heat_source.npy
├── sample_0001_coeff_-0.050_0.100_-0.030/
│   └── ...
└── augmentation_stats.json    # 统计信息
```

---

## 故障排查

**Q: 提示"无有效样本"**
A: 检查目录结构，确保包含`sample_XXXX/temperature.npy`

**Q: 导入错误**
A: 确保在项目根目录运行，或将项目路径添加到PYTHONPATH

**Q: 内存不足**
A: 使用`--max-samples`限制处理数量

**Q: 系数如何选择**
A: 从小系数开始（±0.1），验证后逐步增大

---

## 更多资源

- **完整指南:**
  - [数据集分析指南](./docs/ANALYSIS_GUIDE.md)
  - [数据增强指南](./docs/AUGMENTATION_GUIDE.md)

- **重构总结:**
  - [重构完成报告](./ANALYSIS_AUGMENTATION_REFACTORING_SUMMARY.md)

- **模块文档:**
  - [Analysis API](./simdrivesate/analysis/)
  - [Augmentation API](./simdrivesate/augmentation/)

---

**状态：** 生产就绪 ✨  
**版本：** 1.0  
**更新日期：** 2025-10-10


