# ⚠️ 通道顺序不匹配问题

## 🔴 严重问题：配置与实际不一致！

### 实际打包顺序

从 `simdrivesate/utils/dataset_packaging.py` 第 90-97 行：

```python
input_channels = [
    'component_power',    # Channel 0: 元件功率密度 [W/m²]
    'cooling_sdf',        # Channel 1: 散热窗SDF [m]  ⚠️
    'cooling_temp',       # Channel 2: 散热窗温度 [K]
    'coord_x',            # Channel 3: 坐标X [m]
    'coord_y',            # Channel 4: 坐标Y [m]
    'component_sdf'       # Channel 5+: 元件SDF [m]  ⚠️
]
```

### 配置文件映射

从 `configs/aug_config_simple.yaml` 第 13-19 行：

```yaml
channel_mapping:
  component_power: 0      # 元件功率密度 [W/m²]
  component_sdf: 1        # 元件SDF场 [m]      ⚠️ 错误！
  cooling_temp: 2         # 散热温度 [K]
  coord_x: 3              # X坐标 [m]
  coord_y: 4              # Y坐标 [m]
  cooling_sdf: 5          # 散热SDF场 [m]      ⚠️ 错误！
```

## ❌ 不匹配的通道

| 通道索引 | 实际内容 | 配置认为的内容 | 状态 |
|---------|----------|---------------|------|
| 0 | component_power | component_power | ✅ 正确 |
| 1 | **cooling_sdf** | **component_sdf** | ❌ **错误！** |
| 2 | cooling_temp | cooling_temp | ✅ 正确 |
| 3 | coord_x | coord_x | ✅ 正确 |
| 4 | coord_y | coord_y | ✅ 正确 |
| 5+ | **component_sdf** | **cooling_sdf** | ❌ **错误！** |

## 🎯 影响分析

### 1. 错误的 q0 提取

当前脚本从错误的通道提取 q0：

```python
# 配置说: component_sdf 在通道 1
# 实际上: 通道 1 是 cooling_sdf！
component_sdf_q0 = extract_from_channel_1()  # 实际提取的是 cooling_sdf 的值
```

### 2. 错误的物理边界

```yaml
bounds:
  component_sdf: [0.01, 0.20]  # 以为是元件SDF的边界
  cooling_sdf: [0.01, 1.00]    # 以为是散热SDF的边界
```

但实际上：
- 通道 1 (cooling_sdf 实际值) 被当成 component_sdf，应用了 [0.01, 0.20] 的边界
- 通道 5+ (component_sdf 实际值) 被当成 cooling_sdf，应用了 [0.01, 1.00] 的边界

### 3. 之前分析的"配置错误"实际上是通道错位！

之前我们发现：
```
配置边界: component_sdf [0.01, 0.20]
实际 q0: [0.48, 1.13]  ← 完全超出
```

**真相**：
- 配置边界 [0.01, 0.20] 是给 component_sdf 的
- 但实际提取的是 **cooling_sdf** (通道1)
- cooling_sdf 的典型值确实在 0.3-0.5 范围，符合我们看到的 q0 值！

## ✅ 修正方案

### 方案 1: 修改配置文件（推荐）

```yaml
channel_mapping:
  component_power: 0      # ✅ 正确
  cooling_sdf: 1          # ✏️ 修改：1 → cooling_sdf (不是 component_sdf)
  cooling_temp: 2         # ✅ 正确
  coord_x: 3              # ✅ 正确
  coord_y: 4              # ✅ 正确
  component_sdf: 5        # ✏️ 修改：5 → component_sdf (不是 cooling_sdf)

# 同时修改边界
bounds:
  component_power: [100.0, 2000.0]
  cooling_sdf: [0.30, 0.60]       # ✏️ 修改：对应通道1（cooling_sdf）
  cooling_temp: [250.0, 300.0]
  coord_x: [0.15, 0.70]
  coord_y: [0.15, 0.70]
  component_sdf: [0.80, 1.20]     # ✏️ 修改：对应通道5+（component_sdf）
```

### 方案 2: 修改打包代码（不推荐）

修改 `dataset_packaging.py` 的通道顺序以匹配配置。

**不推荐原因**：数据已经打包，重新打包成本高。

## 🔍 验证步骤

修正后，运行验证脚本：

```bash
python scripts/check_actual_q0.py
```

预期结果：
```
component_sdf: [0.80, 1.20]  # 通道5+，实际是元件SDF
cooling_sdf: [0.30, 0.60]    # 通道1，实际是散热SDF
```

所有 q0 应该在边界内！

## 📊 正确的配置（完整版）

```yaml
version: 2

channel_mapping:
  component_power: 0      # Channel 0: 元件功率密度
  cooling_sdf: 1          # Channel 1: 散热窗SDF
  cooling_temp: 2         # Channel 2: 散热温度
  coord_x: 3              # Channel 3: X坐标
  coord_y: 4              # Channel 4: Y坐标
  component_sdf: 5        # Channel 5+: 元件SDF (可能多通道)

dim_exponents:
  component_power: [1, 0, -3, 0]    # W/m² = kg/s³
  cooling_sdf: [0, 1, 0, 0]         # 长度 [m]
  cooling_temp: [0, 0, 0, 1]        # 温度 [K]
  coord_x: [0, 1, 0, 0]             # 长度 [m]
  coord_y: [0, 1, 0, 0]             # 长度 [m]
  component_sdf: [0, 1, 0, 0]       # 长度 [m]

q0_extraction:
  component_power: mean
  cooling_sdf: max           # 散热窗SDF → 最大距离
  cooling_temp: mean
  coord_x: mean_abs
  coord_y: mean_abs
  component_sdf: max         # 元件SDF → 最大距离

bounds:
  component_power: [100.0, 2000.0]
  cooling_sdf: [0.30, 0.60]         # 基于实际数据调整
  cooling_temp: [250.0, 300.0]
  coord_x: [0.15, 0.70]
  coord_y: [0.15, 0.70]
  component_sdf: [0.80, 1.20]       # 基于实际数据调整

data_format: NHWC

sampling:
  method: uniform
  box_range: 0.1
  max_trials: 50
  oversample_factor: 3
  seed: null
```

## 🎓 教训

1. **配置必须与实现严格对应** - 通道索引是硬编码的，配置错误会导致物理量错位
2. **文档很重要** - dataset_packaging.py 的注释明确说明了顺序，但配置文件没有参照
3. **验证很必要** - 应该有自动化测试验证配置与实际的一致性

## ⚠️ 紧急行动

**请立即修正配置文件并重新生成 alpha 参数！**

当前生成的 alpha 参数虽然数值上可用（因为核心约束满足），但物理意义上是基于错误的通道映射。

