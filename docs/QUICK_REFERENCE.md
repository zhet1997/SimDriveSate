# 快速参考 - 通道映射与边界

## 📋 正确的通道顺序

### H5 数据打包顺序 (`dataset_packaging.py`)

```
Channel 0: component_power    (元件功率密度)
Channel 1: cooling_sdf        (散热窗SDF)
Channel 2: cooling_temp       (散热温度)
Channel 3: coord_x            (X坐标)
Channel 4: coord_y            (Y坐标)
Channel 5+: component_sdf     (元件SDF，可能多通道)
```

### 配置文件映射 (`aug_config_simple.yaml`)

```yaml
channel_mapping:
  component_power: 0   ✅
  cooling_sdf: 1       ✅
  cooling_temp: 2      ✅
  coord_x: 3           ✅
  coord_y: 4           ✅
  component_sdf: 5     ✅
```

## 📊 边界设置对照表

| 通道 | 物理量 | 实际范围 | 配置边界 | 余量 |
|------|--------|---------|---------|------|
| 0 | component_power | [141, 442] W/m² | [100, 500] | ✅ 充足 |
| 1 | cooling_sdf | [0.48, 1.13] m | [0.45, 1.20] | ✅ 充足 |
| 2 | cooling_temp | [268, 275] K | [260, 280] | ✅ 充足 |
| 3 | coord_x | [0.18, 0.27] m | [0.15, 0.30] | ✅ 充足 |
| 4 | coord_y | [0.18, 0.27] m | [0.15, 0.30] | ✅ 充足 |
| 5+ | component_sdf | [0.35, 0.53] m | [0.30, 0.60] | ✅ 充足 |

## ⚙️ 采样参数说明

```yaml
sampling:
  method: uniform            # 均匀分布采样
  box_range: 0.15            # η ∈ [-0.15, 0.15]
  max_trials: 50             # 最多尝试50次
  oversample_factor: 5       # 每次生成 need×5 个候选
```

### box_range 对比

| 值 | 体积 | 缩放范围 | 说明 |
|----|------|---------|------|
| 0.05 | 0.001 | [0.95, 1.05] | 太小 ❌ |
| 0.10 | 0.008 | [0.90, 1.11] | 较小 ⚠️ |
| **0.15** | **0.027** | **[0.86, 1.16]** | **推荐** ✅ |
| 0.20 | 0.064 | [0.82, 1.22] | 较大 ⚠️ |

## 🎯 性能指标

修正后的表现：

```
✅ 超界样本: 0/50
✅ 平均可行率: 26%
✅ Fallback率: 0%
✅ 约束满足: 100%
```

## 🔧 故障排查

### 问题：大量 fallback

**症状**:
```
WARNING - Fallback to unconstrained eta: accepted=0
```

**检查清单**:

1. ✅ 通道映射是否正确？
   ```bash
   # 对比 configs/aug_config_simple.yaml 和 dataset_packaging.py
   ```

2. ✅ 边界是否包含实际数据？
   ```bash
   python scripts/check_actual_q0.py
   # 检查是否有超界样本
   ```

3. ✅ box_range 是否合理？
   ```yaml
   # 推荐 0.10 - 0.20 之间
   box_range: 0.15
   ```

### 问题：可行率过低 (< 10%)

**可能原因**:
- 边界过窄
- box_range 过小
- 某个物理量约束过严

**解决方法**:
1. 放宽边界 10-20%
2. 增大 box_range
3. 增加 max_trials 和 oversample_factor

## 📚 相关文档

- 完整分析：`CONSTRAINT_SAMPLING_EXPLAINED.md`
- 问题总结：`PROBLEM_SOLVED.md`
- 边界指南：`BOUNDS_CORRECTION_GUIDE.md`
- 通道对照：`CHANNEL_ORDER_MISMATCH.md`

