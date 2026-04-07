# 数据集分析指南

本指南介绍如何使用analysis模块进行数据集级别的分析。

## 概述

analysis模块提供数据集整体分析功能，专注于：
- t-SNE降维和可视化
- 数据集对比分析
- 特征分布统计

## 快速开始

### 命令行使用

```bash
# 基本用法：对比两个数据集
python scripts/analyze_dataset.py \
    --dataset1 ./dataset_v1 \
    --dataset2 ./dataset_v2 \
    --output ./analysis_results

# 指定多个perplexity值
python scripts/analyze_dataset.py \
    --dataset1 ./dataset_v1 \
    --dataset2 ./dataset_v2 \
    --output ./analysis_results \
    --perplexity 30,50,100

# 自定义数据集名称
python scripts/analyze_dataset.py \
    --dataset1 ./old_dataset \
    --dataset2 ./new_dataset \
    --output ./comparison \
    --name1 "旧版数据集" \
    --name2 "新版数据集"
```

### Python API使用

```python
from pathlib import Path
from simdrivesate.analysis import (
    compare_datasets_tsne,
    plot_tsne_comparison,
    save_tsne_statistics
)

# 执行t-SNE分析
result = compare_datasets_tsne(
    dataset1_root=Path("./dataset_v1"),
    dataset2_root=Path("./dataset_v2"),
    feature_name="temperature",
    perplexity=30,
    use_pca=True,
    pca_components=50
)

# 可视化
plot_tsne_comparison(
    features_tsne=result['features_tsne'],
    labels=result['labels'],
    save_path="./tsne_result.png"
)

# 保存统计
save_tsne_statistics(result, "./stats.csv")
```

## 功能详解

### 1. t-SNE分析

t-SNE是一种非线性降维方法，可以将高维数据投影到2D/3D空间进行可视化。

**主要函数:**
- `load_dataset_features()` - 加载数据集特征
- `compare_datasets_tsne()` - 对比分析
- `plot_tsne_comparison()` - 可视化结果

**参数说明:**
- `perplexity`: 困惑度，影响局部/全局结构平衡（推荐：30-50）
- `use_pca`: 是否PCA预降维（推荐：True，加速计算）
- `pca_components`: PCA目标维度（默认：50）

### 2. 数据加载

```python
from simdrivesate.analysis import load_dataset_features

features, labels, sample_ids = load_dataset_features(
    dataset_root=Path("./dataset"),
    feature_name="temperature",  # 特征文件名
    dataset_label="dataset1"
)

# features shape: (N, 65536) - 展平的256x256特征
# labels: 数据集标签
# sample_ids: 样本ID列表
```

### 3. 可视化选项

#### t-SNE散点图

```python
from simdrivesate.analysis import plot_tsne_comparison

plot_tsne_comparison(
    features_tsne=result['features_tsne'],
    labels=result['labels'],
    save_path="./comparison.png",
    dataset_names={
        'dataset1': '原始数据集',
        'dataset2': '增强数据集'
    }
)
```

#### 特征分布对比

```python
from simdrivesate.analysis import plot_dataset_distribution

plot_dataset_distribution(
    features=features,
    labels=labels,
    save_path="./distribution.png",
    n_features=6  # 显示前6个特征
)
```

## 输出说明

### 命令行工具输出

```
analysis_results/
├── tsne_comparison_perplexity_30.png    # t-SNE可视化（perplexity=30）
├── tsne_stats_perplexity_30.csv         # 统计信息
├── tsne_comparison_perplexity_50.png    # t-SNE可视化（perplexity=50）
├── tsne_stats_perplexity_50.csv
└── sample_count_comparison.png          # 样本数量对比
```

### CSV统计文件格式

| sample_id | dataset | tsne_dim1 | tsne_dim2 |
|-----------|---------|-----------|-----------|
| dataset1_sample_0001 | dataset1 | -12.34 | 5.67 |
| dataset2_sample_0001 | dataset2 | 8.91 | -3.45 |

## 应用场景

### 1. 验证数据增强效果

对比原始数据集和增强后的数据集：

```bash
python scripts/analyze_dataset.py \
    --dataset1 ./original_data \
    --dataset2 ./augmented_data \
    --output ./validation \
    --name1 "原始" \
    --name2 "增强"
```

**期望结果:** 增强数据应该覆盖原始数据的分布，并有合理的扩展。

### 2. 对比不同版本数据集

```bash
python scripts/analyze_dataset.py \
    --dataset1 ./v1_dataset \
    --dataset2 ./v2_dataset \
    --output ./version_comparison
```

**用途:** 检查数据集更新是否改变了整体分布。

### 3. 检测数据集偏差

如果两个数据集在t-SNE图中完全分离，可能存在系统性差异。

## 最佳实践

1. **选择合适的perplexity:**
   - 小数据集（<500样本）：perplexity=10-30
   - 中等数据集（500-5000样本）：perplexity=30-50
   - 大数据集（>5000样本）：perplexity=50-100

2. **使用PCA预降维:**
   - 高维数据（>1000维）建议先PCA到50-100维
   - 加速t-SNE计算

3. **多个perplexity值:**
   - 不同perplexity可能揭示不同尺度的结构
   - 推荐：30,50

4. **解释t-SNE结果:**
   - 点的距离表示相似度
   - 簇表示相似样本群
   - 但绝对距离意义有限，关注相对位置

## 故障排查

**Q: 报错"样本数量为0"**
A: 检查数据集目录结构，确保包含`sample_XXXX/temperature.npy`

**Q: t-SNE运行很慢**
A: 启用PCA预降维 `--no-pca`改为默认（启用）

**Q: 两个数据集完全分离**
A: 可能存在系统性差异（如不同的生成参数），检查数据生成流程

## 更多资源

- [API文档](../simdrivesate/analysis/)
- [示例脚本](../scripts/analyze_dataset.py)
- [增强指南](./AUGMENTATION_GUIDE.md)


