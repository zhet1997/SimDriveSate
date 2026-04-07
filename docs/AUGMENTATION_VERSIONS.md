# 数据增强脚本版本说明

本项目提供两个版本的 Buckingham π 定理数据增强脚本，满足不同使用场景。

---

## 版本对比

| 特性 | 简化版 (v2) | 通用版 (v1) |
|------|------------|------------|
| **脚本文件** | `scripts/augment_h5_simple.py` | `scripts/augment_h5.py` |
| **配置文件** | `configs/aug_config_simple.yaml` | `configs/aug_satellite_template.yaml` |
| **代码行数** | ~440 行 | ~400 行 |
| **配置复杂度** | ⭐ 简单 | ⭐⭐⭐ 复杂 |
| **可读性** | ⭐⭐⭐ 高 | ⭐⭐ 中 |
| **数据源** | 仅 inputs 通道 | inputs + metadata |
| **多通道聚合** | ❌ 不支持 | ✅ 支持 |
| **适用场景** | 标准化数据集 | 通用场景 |

---

## 简化版 (v2) - 推荐日常使用

### 文件
- 脚本: `scripts/augment_h5_simple.py`
- 配置: `configs/aug_config_simple.yaml`
- 文档: `docs/augmentation_simple_guide.md`

### 特点
✅ **配置直观**：扁平化结构，易于理解和修改
✅ **代码简洁**：核心逻辑清晰，易于维护
✅ **快速上手**：5分钟即可完成配置

### 使用示例
```bash
python scripts/augment_h5_simple.py \
    --input dataset.h5 \
    --output dataset_aug.h5 \
    --config configs/aug_config_simple.yaml \
    --n_samples 1000
```

### 配置示例
```yaml
channel_mapping:
  component_power: 0
  component_sdf: 1

dim_exponents:
  component_power: [1, 0, -3, 0]
  component_sdf: [0, 1, 0, 0]

q0_extraction:
  component_power: mean
  component_sdf: max

bounds:
  component_power: [100.0, 1500.0]
  component_sdf: [0.01, 0.20]
```

---

## 通用版 (v1) - 复杂场景使用

### 文件
- 脚本: `scripts/augment_h5.py`
- 配置: `configs/aug_satellite_template.yaml`
- 模块: `simdrivesate/augmentation/h5_augmentation.py`
- 文档: `docs/q0_extraction_explanation.md`

### 特点
✅ **功能完整**：支持 metadata、多通道聚合等高级功能
✅ **高度灵活**：可处理各种复杂的数据结构
✅ **模块化**：核心逻辑封装在独立模块中

### 使用示例
```bash
python scripts/augment_h5.py \
    --input dataset.h5 \
    --output dataset_aug.h5 \
    --config configs/aug_satellite_template.yaml \
    --n_samples 1000
```

### 配置示例
```yaml
channels:
  - name: component_power
    dim_exponents: [1, 0, -3, 0]
    h5:
      source: inputs
      indices: 0
      reduce_spatial: mean
    bounds: [100, 1500]
  
  - name: boundary_temp
    dim_exponents: [0, 0, 0, 1]
    h5:
      source: metadata      # ← 支持从 metadata 读取
      key: boundary_temperature
    bounds: [250, 300]
  
  - name: component_sdf
    dim_exponents: [0, 1, 0, 0]
    h5:
      source: inputs
      indices: [5, 6, 7]    # ← 支持多通道聚合
      reduce_spatial: mean
      reduce_channels: max
    bounds: [0.01, 0.2]
```

---

## 如何选择

### 使用简化版 (v2)，如果：
- ✅ 你的数据集是标准化的（所有特征在 inputs 中）
- ✅ 每个物理量对应一个通道（无需多通道聚合）
- ✅ 你需要频繁修改配置
- ✅ 你是第一次使用数据增强

### 使用通用版 (v1)，如果：
- ✅ 你需要从 metadata 提取特征（如边界温度）
- ✅ 你需要多通道聚合（如多个SDF通道合并为一个特征）
- ✅ 你的数据结构不规范
- ✅ 你需要更高的灵活性

---

## 功能对比详解

### 1. 数据源支持

| 数据源 | 简化版 | 通用版 |
|--------|--------|--------|
| inputs 通道 | ✅ | ✅ |
| metadata | ❌ | ✅ |

**简化版示例**：
```yaml
channel_mapping:
  component_power: 0  # 从 inputs[:, :, :, 0] 读取
```

**通用版示例**：
```yaml
- name: boundary_temp
  h5:
    source: metadata  # 从 metadata['boundary_temperature'] 读取
    key: boundary_temperature
```

---

### 2. 多通道聚合

| 功能 | 简化版 | 通用版 |
|------|--------|--------|
| 单通道 | ✅ | ✅ |
| 多通道聚合 | ❌ | ✅ |

**简化版**：每个物理量对应一个通道
```yaml
channel_mapping:
  component_sdf: 1  # 单个通道
```

**通用版**：可以将多个通道聚合为一个物理量
```yaml
- name: component_sdf
  h5:
    indices: [5, 6, 7]        # 3个SDF通道
    reduce_spatial: mean      # 每个通道先空间平均
    reduce_channels: max      # 再跨通道取最大值
```

---

### 3. 配置复杂度

**简化版**：扁平化，分类清晰
```yaml
channel_mapping: {...}      # 通道索引
dim_exponents: {...}        # 量纲
q0_extraction: {...}        # 提取方式
bounds: {...}               # 边界
```

**通用版**：嵌套结构，信息集中
```yaml
channels:
  - name: xxx
    dim_exponents: [...]
    h5:
      source: ...
      indices: ...
      reduce_spatial: ...
    bounds: [...]
```

---

## 迁移建议

### 从通用版迁移到简化版

**步骤**：
1. 检查是否使用了 metadata（如有则不能迁移）
2. 检查是否使用了多通道聚合（如有则不能迁移）
3. 按照 `docs/augmentation_simple_guide.md` 中的迁移指南操作

**自动检查脚本**（可选）：
```python
import yaml

with open('configs/aug_satellite_template.yaml') as f:
    cfg = yaml.safe_load(f)

can_migrate = True
for ch in cfg['channels']:
    src = ch['h5']
    if src.get('source') == 'metadata':
        print(f"❌ 通道 {ch['name']} 使用了 metadata，无法迁移")
        can_migrate = False
    if isinstance(src.get('indices'), list):
        print(f"❌ 通道 {ch['name']} 使用了多通道聚合，无法迁移")
        can_migrate = False

if can_migrate:
    print("✅ 可以迁移到简化版")
```

---

## 性能对比

| 指标 | 简化版 | 通用版 |
|------|--------|--------|
| 配置加载速度 | 快 | 快 |
| q0 提取速度 | 快 | 中等（需处理复杂逻辑） |
| 总体速度 | ⭐⭐⭐ | ⭐⭐ |
| 内存占用 | 相同 | 相同 |

*注：性能差异主要体现在配置解析和 q0 提取阶段，对于大规模数据集影响较小。*

---

## 常见问题

### Q: 两个版本可以共存吗？
**A**: 可以！它们使用不同的配置文件和脚本，互不影响。

### Q: 如何知道我的数据集适合哪个版本？
**A**: 运行以下命令检查数据结构：
```python
import h5py
with h5py.File('dataset.h5', 'r') as f:
    print("Keys:", list(f.keys()))
    print("Inputs shape:", f['inputs'].shape)
    if 'metadata' in f:
        print("Metadata keys:", list(f['metadata'].keys()))
```
- 如果只有 inputs/outputs，用简化版
- 如果需要 metadata，用通用版

### Q: 简化版会替代通用版吗？
**A**: 不会。两者定位不同：
- 简化版：日常使用，快速配置
- 通用版：复杂场景，高级功能

---

## 更新历史

- **v2 (2025-10-16)**: 新增简化版，优化配置结构
- **v1 (2025-10-15)**: 初始版本，支持完整功能

---

## 反馈与建议

如果你有任何问题或建议，欢迎反馈！

