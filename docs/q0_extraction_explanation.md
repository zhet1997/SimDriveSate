# q0 提取过程详解

## 什么是 q0？

`q0` 是**特征尺度向量**（Characteristic Scale Vector），用于 Buckingham π 定理的无量纲化过程。

### 核心概念

在物理问题中，每个物理量都有量纲（如长度 [L]、时间 [T]、温度 [Θ]）。为了：
1. **消除量纲影响**：使不同尺度的问题可比较
2. **减少参数空间**：通过无量纲化减少独立变量数量
3. **提高数值稳定性**：避免数值计算中的尺度不匹配

我们需要将有量纲的物理量转换为无量纲形式：

```
无量纲化公式：π = Q / Q₀
```

其中：
- `Q`：原始物理量（如某处的温度300K）
- `Q₀`：该物理量的特征尺度（如参考温度280K）
- `π`：无量纲数（如 π = 300/280 ≈ 1.07）

`q0` 就是所有物理量的 `Q₀` 的集合。

---

## `extract_q0_from_h5` 函数的工作流程

### 输入参数
- `h5`: H5 数据集文件（包含多个样本的输入/输出数据）
- `sample_idx`: 要处理的样本索引
- `yaml_cfg`: 配置文件，定义如何提取每个物理量的特征值

### 输出
- `q0`: 特征尺度向量，shape `(n_channels,)`，每个元素对应一个物理量的特征值

---

## 五个关键步骤

### 步骤 1: 获取配置信息

```python
axis_hint = str(yaml_cfg.get("axis", "auto"))  # NCHW 或 NHWC
channels_cfg = yaml_cfg["channels"]  # 通道配置列表
q0_vals: List[float] = []  # 收集结果
```

**配置示例**（YAML格式）：
```yaml
channels:
  - name: "power_density"
    h5:
      source: "inputs"
      indices: 0  # 第0个通道
      reduce_spatial: "mean"  # 空间平均
    
  - name: "boundary_temp"
    h5:
      source: "metadata"
      key: "boundary_temperature"  # 直接读标量
```

---

### 步骤 2: 加载并预处理输入数据

```python
# 读取样本数据
sample = _get_input_sample(h5, sample_idx)  # shape: (H, W, C) 或 (C, H, W)

# 检测通道轴位置
axis_c, (N, C, H, W) = _detect_channel_axis(sample[None, ...], axis_hint)

# 统一转换为 CHW 格式
if axis_c == 3:  # NHWC -> CHW
    sample = np.transpose(sample, (2, 0, 1))
```

**为什么要统一格式？**
- 不同数据集可能使用不同的通道顺序（NCHW vs NHWC）
- 统一为 CHW 格式方便后续索引：`sample[channel_idx]` 直接得到 2D 图像

**示例**：
- 输入：`(256, 256, 6)` — NHWC 格式
- 输出：`(6, 256, 256)` — CHW 格式

---

### 步骤 3: 遍历通道配置，提取特征值

#### 情况 A：从 metadata 提取（标量）

```python
if src.get("source") == "metadata":
    arr = h5["metadata"][key]
    val = float(arr[sample_idx])
    q0_vals.append(val)
```

**适用场景**：
- 边界温度（每个样本一个值）
- 导热系数（每个样本一个值）
- 布局域尺寸（每个样本一个值）

**示例**：
```python
h5["metadata"]["boundary_temperature"] = [280.0, 285.0, 290.0, ...]
# 对于 sample_idx=0，提取 280.0
```

---

#### 情况 B1：从 inputs 提取单个通道

```python
if isinstance(indices, int):
    ch_arr = inputs_sample[indices]  # shape: (H, W)
    val = _reduce_spatial(ch_arr, reduce_spatial)  # 归约为标量
    q0_vals.append(val)
```

**空间归约方式**：
- `mean`: 整个2D场的平均值
- `max`: 整个2D场的最大值
- `min`: 整个2D场的最小值

**示例**：
```python
# 功率密度场
ch_arr = [[100, 200, 0],
          [150, 250, 0],
          [0,   0,   0]]  # W/m²

# reduce_spatial="mean"
val = np.mean(ch_arr) = 83.33 W/m²  # 作为功率密度的特征尺度
```

---

#### 情况 B2：从 inputs 提取多个通道

```python
else:  # indices 是一个列表
    vals: List[float] = []
    for idx in indices:
        ch_arr = inputs_sample[idx]
        vals.append(_reduce_spatial(ch_arr, reduce_spatial))
    
    # 跨通道归约
    if reduce_channels == "mean":
        q0_vals.append(float(np.nanmean(vals)))
```

**适用场景**：
- 多个元件的 SDF 通道（如 5 个元件 → 5 个 SDF 通道）
- 需要合并为一个特征尺度

**示例**：
```python
# 3 个元件 SDF 通道
indices = [5, 6, 7]

# 每个通道先空间归约
vals = [
    _reduce_spatial(inputs_sample[5], "mean"),  # 元件1 SDF 平均 = 0.008
    _reduce_spatial(inputs_sample[6], "mean"),  # 元件2 SDF 平均 = 0.012
    _reduce_spatial(inputs_sample[7], "mean"),  # 元件3 SDF 平均 = 0.010
]

# 再跨通道归约
q0_val = np.mean(vals) = 0.010  # 元件 SDF 的特征尺度
```

---

### 步骤 4: 转换为 numpy 数组

```python
q0 = np.asarray(q0_vals, dtype=np.float64)
```

**示例输出**：
```python
q0 = [83.33,    # power_density 特征尺度 [W/m²]
      0.010,    # component_sdf 特征尺度 [m]
      0.008,    # cooling_sdf 特征尺度 [m]
      280.0,    # boundary_temp 特征尺度 [K]
      0.5,      # coord_x 特征尺度 [m]
      0.5]      # coord_y 特征尺度 [m]
```

---

### 步骤 5: 安全性检查

```python
for i, name in enumerate(bound_names):
    if not np.isfinite(safe[i]) or safe[i] <= 1e-6:
        # 设置安全默认值
        if name.endswith("_sdf"):
            safe[i] = 0.005  # 5mm
        elif "power" in name:
            safe[i] = 1.0    # 1 W/m²
        elif "temp" in name:
            safe[i] = 200.0  # 200 K
```

**为什么需要这一步？**

1. **防止除零错误**：无量纲化时需要 `Q / Q₀`，如果 `Q₀=0` 会出错
2. **处理异常数据**：某些样本可能有 NaN 或 Inf 值
3. **数值稳定性**：避免极小值导致的数值溢出

**示例场景**：
```python
# 问题：某个样本的功率密度全为0（没有热源）
ch_arr = np.zeros((256, 256))
val = np.mean(ch_arr) = 0.0  # ❌ 不能用作特征尺度

# 解决：替换为安全默认值
if val <= 1e-6:
    val = 1.0  # ✓ 使用 1 W/m² 作为默认特征尺度
```

---

## 完整示例

### YAML 配置
```yaml
channels:
  - name: "power_density"
    h5:
      source: "inputs"
      indices: 0
      reduce_spatial: "mean"
  
  - name: "component_sdf"
    h5:
      source: "inputs"
      indices: [5, 6, 7]  # 多通道
      reduce_spatial: "mean"
      reduce_channels: "mean"
  
  - name: "boundary_temp"
    h5:
      source: "metadata"
      key: "boundary_temperature"
```

### H5 数据结构
```python
h5["inputs"][0] = np.array([
    power_density,      # Channel 0: (256, 256)
    cooling_sdf,        # Channel 1: (256, 256)
    cooling_temp,       # Channel 2: (256, 256)
    coord_x,            # Channel 3: (256, 256)
    coord_y,            # Channel 4: (256, 256)
    component_sdf_1,    # Channel 5: (256, 256)
    component_sdf_2,    # Channel 6: (256, 256)
    component_sdf_3,    # Channel 7: (256, 256)
])

h5["metadata"]["boundary_temperature"] = [280.0, 285.0, ...]
```

### 提取过程
```python
q0 = extract_q0_from_h5(h5, sample_idx=0, yaml_cfg)

# 结果
q0 = [
    85.5,   # power_density: mean(Channel 0)
    0.009,  # component_sdf: mean([Channel 5, 6, 7])
    280.0   # boundary_temp: metadata
]
```

---

## 总结

`extract_q0_from_h5` 函数的核心任务是：

1. **从 2D 场中提取标量**：通过空间归约（mean/max）
2. **从多通道中提取标量**：通过跨通道归约（mean/max）
3. **从元数据中提取标量**：直接读取
4. **组合成特征向量**：用于后续的无量纲化
5. **确保数值安全**：处理异常值和边界情况

这个 `q0` 向量是 Buckingham π 定理数据增强的基础！
