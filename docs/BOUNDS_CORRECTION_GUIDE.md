# 边界修正指南

## 🔍 实际数据分析（基于 check_actual_q0.py 输出）

### 真实的 q0 范围

| 通道 | 物理量 | 实际 q0 范围 | 当前配置边界 | 状态 |
|------|--------|-------------|-------------|------|
| 0 | component_power | [141, 442] | [100, 500] | ✅ 合理 |
| 1 | **cooling_sdf** | **[0.48, 1.13]** | [0.30, 0.60] | ❌ **上限太小** |
| 2 | cooling_temp | [268, 275] | [260, 280] | ✅ 合理 |
| 3 | coord_x | [0.18, 0.27] | [0.15, 0.30] | ✅ 合理 |
| 4 | coord_y | [0.18, 0.27] | [0.15, 0.30] | ✅ 合理 |
| 5+ | **component_sdf** | **[0.35, 0.53]** | [0.40, 1.20] | ⚠️ **下限略大** |

### 关键发现

1. **cooling_sdf (通道1)**:
   - 实际：0.48 ~ 1.13 m
   - 配置：0.30 ~ 0.60 m
   - 问题：**45/50 样本超出上限**！

2. **component_sdf (通道5+)**:
   - 实际：0.35 ~ 0.53 m
   - 配置：0.40 ~ 1.20 m
   - 问题：10/50 样本低于下限

## ✅ 正确的边界配置

```yaml
bounds:
  component_power: [100.0, 500.0]     # ✅ 保持
  cooling_sdf: [0.45, 1.20]           # ✏️ 修正：0.60 → 1.20
  cooling_temp: [260.0, 280.0]        # ✅ 保持
  coord_x: [0.15, 0.30]               # ✅ 保持
  coord_y: [0.15, 0.30]               # ✅ 保持
  component_sdf: [0.30, 0.60]         # ✏️ 修正：0.40 → 0.30, 1.20 → 0.60
```

### 逻辑

1. **cooling_sdf**: 
   - 覆盖实际范围 [0.48, 1.13] + 留余量
   - 设置为 [0.45, 1.20]

2. **component_sdf**:
   - 覆盖实际范围 [0.35, 0.53] + 留余量
   - 设置为 [0.30, 0.60]

## ✅ 采样参数调整

当前问题：
```yaml
box_range: 0.05  # 太小！
```

影响：
- 盒体积：0.001
- 缩放范围：±5%
- 可行域极小

### 推荐设置

```yaml
sampling:
  method: uniform
  box_range: 0.15              # 从 0.05 → 0.15 (增加3倍)
  max_trials: 50               # 从 100 → 50 (减少，因为可行率会提高)
  oversample_factor: 5         # 保持
```

### 参数含义

| box_range | 盒体积 | 缩放范围 | 说明 |
|-----------|--------|----------|------|
| 0.05 | 0.001 | ±5% | 太保守，可行域极小 |
| 0.10 | 0.008 | ±10% | 较保守 |
| 0.15 | 0.027 | ±16% | **推荐**，平衡 |
| 0.20 | 0.064 | ±22% | 较激进 |

## 📊 预期效果

### 修正前
```
边界不匹配 + box_range 太小
→ 可行率 ≈ 0%
→ 全部 fallback
```

### 修正后
```
边界匹配 + box_range 合理
→ 可行率 > 30%
→ 大部分样本满足约束
```

## 🔧 快速修正步骤

1. **编辑配置文件**
   ```bash
   vim configs/aug_config_simple.yaml
   ```

2. **修改两处**
   ```yaml
   # 第71-77行：bounds
   bounds:
     component_power: [100.0, 500.0]
     cooling_sdf: [0.45, 1.20]         # ← 改这里
     cooling_temp: [260.0, 280.0]
     coord_x: [0.15, 0.30]
     coord_y: [0.15, 0.30]
     component_sdf: [0.30, 0.60]       # ← 改这里
   
   # 第89-95行：sampling
   sampling:
     method: uniform
     box_range: 0.15                   # ← 改这里
     max_trials: 50                    # ← 改这里
     oversample_factor: 5
   ```

3. **重新生成**
   ```bash
   bash run_augment_heat_dataset.sh
   ```

4. **验证**
   ```bash
   python scripts/check_actual_q0.py
   # 应该看到 0 个超界样本
   ```

## 🎯 理解错误的根源

### 为什么会搞混？

之前分析时的假设：
```
cooling_sdf 是"散热窗到边界的距离"
→ 应该比较小（0.3-0.6）

component_sdf 是"元件到边界的距离"  
→ 可能比较大（0.4-1.2）
```

但**实际情况正好相反**：
```
cooling_sdf (通道1) 的实际值：0.48-1.13 m （大！）
component_sdf (通道5+) 的实际值：0.35-0.53 m （小）
```

### 教训

❌ **不要根据物理直觉猜测数值范围**

✅ **必须从实际数据中提取**
```python
python scripts/check_actual_q0.py
```

## 📝 完整的正确配置

```yaml
channel_mapping:
  component_power: 0
  cooling_sdf: 1          # ✅ 正确
  cooling_temp: 2
  coord_x: 3
  coord_y: 4
  component_sdf: 5        # ✅ 正确

bounds:
  component_power: [100.0, 500.0]
  cooling_sdf: [0.45, 1.20]       # ✅ 覆盖 [0.48, 1.13]
  cooling_temp: [260.0, 280.0]
  coord_x: [0.15, 0.30]
  coord_y: [0.15, 0.30]
  component_sdf: [0.30, 0.60]     # ✅ 覆盖 [0.35, 0.53]

sampling:
  method: uniform
  box_range: 0.15
  max_trials: 50
  oversample_factor: 5
```

应用此配置后，预期 **80-90% 样本约束满足率 > 50%**。

