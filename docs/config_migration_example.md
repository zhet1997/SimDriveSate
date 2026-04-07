# 配置迁移示例

本文档展示如何将旧版配置转换为新版配置。

---

## 示例：标准热传导数据集

### 旧版配置 (aug_satellite_template.yaml)

```yaml
version: 1
axis: channel_last

channels:
  # 通道0: 功率密度
  - name: component_power
    dim_exponents: [1, 0, -3, 0]
    h5: 
      source: inputs
      indices: 0
      reduce_spatial: mean
    bounds: [100, 1500]

  # 通道1: 元件SDF
  - name: component_sdf
    dim_exponents: [0, 1, 0, 0]
    h5: 
      source: inputs
      indices: 1
      reduce_spatial: max
    bounds: [0.01, 0.20]

  # 通道2: 温度场
  - name: cooling_temp
    dim_exponents: [0, 0, 0, 1]
    h5: 
      source: inputs
      indices: 2
      reduce_spatial: mean
    bounds: [250.0, 300.0]

  # 通道3-4: 坐标
  - name: coord_x
    dim_exponents: [0, 1, 0, 0]
    h5: 
      source: inputs
      indices: 3
      reduce_spatial: mean_abs
    bounds: [0.25, 0.60]

  - name: coord_y
    dim_exponents: [0, 1, 0, 0]
    h5: 
      source: inputs
      indices: 4
      reduce_spatial: mean_abs
    bounds: [0.25, 0.60]

  # 通道5: 散热SDF
  - name: cooling_sdf
    dim_exponents: [0, 1, 0, 0]
    h5: 
      source: inputs
      indices: 5
      reduce_spatial: max
    bounds: [0.01, 1.00]

sampling:
  box_range: 0.2
  distribution: uniform
  max_trials: 10
  seed: null
```

---

### 新版配置 (aug_config_simple.yaml)

```yaml
version: 2

# 1. 提取通道索引 → channel_mapping
channel_mapping:
  component_power: 0
  component_sdf: 1
  cooling_temp: 2
  coord_x: 3
  coord_y: 4
  cooling_sdf: 5

# 2. 提取量纲指数 → dim_exponents
dim_exponents:
  component_power: [1, 0, -3, 0]
  component_sdf: [0, 1, 0, 0]
  cooling_temp: [0, 0, 0, 1]
  coord_x: [0, 1, 0, 0]
  coord_y: [0, 1, 0, 0]
  cooling_sdf: [0, 1, 0, 0]

# 3. 提取归约方式 → q0_extraction
q0_extraction:
  component_power: mean
  component_sdf: max
  cooling_temp: mean
  coord_x: mean_abs
  coord_y: mean_abs
  cooling_sdf: max

# 4. 提取边界 → bounds
bounds:
  component_power: [100.0, 1500.0]
  component_sdf: [0.01, 0.20]
  cooling_temp: [250.0, 300.0]
  coord_x: [0.25, 0.60]
  coord_y: [0.25, 0.60]
  cooling_sdf: [0.01, 1.00]

# 5. 数据格式
data_format: NHWC  # axis: channel_last → NHWC

# 6. 采样参数（基本不变）
sampling:
  method: uniform
  box_range: 0.2
  max_trials: 10
  seed: null
```

---

## 转换规则总结

### 1. 通道索引提取

**旧版**：
```yaml
- name: component_power
  h5:
    indices: 0
```

**新版**：
```yaml
channel_mapping:
  component_power: 0
```

---

### 2. 量纲指数提取

**旧版**：
```yaml
- name: component_power
  dim_exponents: [1, 0, -3, 0]
```

**新版**：
```yaml
dim_exponents:
  component_power: [1, 0, -3, 0]
```

---

### 3. 归约方式提取

**旧版**：
```yaml
h5:
  reduce_spatial: mean
```

**新版**：
```yaml
q0_extraction:
  component_power: mean
```

---

### 4. 边界提取

**旧版**：
```yaml
bounds: [100, 1500]
```

**新版**：
```yaml
bounds:
  component_power: [100.0, 1500.0]
```

---

### 5. 数据格式转换

**旧版**：
```yaml
axis: channel_last  # 或 auto
```

**新版**：
```yaml
data_format: NHWC  # 或 NCHW
```

**对应关系**：
- `channel_last` → `NHWC`
- `channel_first` → `NCHW`
- `auto` → 需手动确定

---

### 6. 采样参数

**旧版**：
```yaml
sampling:
  distribution: uniform    # ← 字段名不同
  box_range: 0.2
  max_trials: 10
```

**新版**：
```yaml
sampling:
  method: uniform          # ← 改为 method
  box_range: 0.2
  max_trials: 10
```

---

## 自动转换脚本

```python
import yaml
from collections import OrderedDict

def convert_config(old_config_path, new_config_path):
    """将旧版配置转换为新版配置"""
    
    # 读取旧配置
    with open(old_config_path, 'r') as f:
        old_cfg = yaml.safe_load(f)
    
    # 初始化新配置
    new_cfg = OrderedDict()
    new_cfg['version'] = 2
    
    # 1. 提取通道映射
    new_cfg['channel_mapping'] = OrderedDict()
    for ch in old_cfg['channels']:
        name = ch['name']
        indices = ch['h5']['indices']
        
        # 检查是否为单通道
        if isinstance(indices, list):
            print(f"警告: 通道 {name} 使用多通道聚合，无法自动转换")
            continue
        
        # 检查数据源
        if ch['h5'].get('source') == 'metadata':
            print(f"警告: 通道 {name} 使用 metadata，无法自动转换")
            continue
        
        new_cfg['channel_mapping'][name] = indices
    
    # 2. 提取量纲指数
    new_cfg['dim_exponents'] = OrderedDict()
    for ch in old_cfg['channels']:
        name = ch['name']
        if name in new_cfg['channel_mapping']:
            new_cfg['dim_exponents'][name] = ch['dim_exponents']
    
    # 3. 提取归约方式
    new_cfg['q0_extraction'] = OrderedDict()
    for ch in old_cfg['channels']:
        name = ch['name']
        if name in new_cfg['channel_mapping']:
            new_cfg['q0_extraction'][name] = ch['h5']['reduce_spatial']
    
    # 4. 提取边界
    new_cfg['bounds'] = OrderedDict()
    for ch in old_cfg['channels']:
        name = ch['name']
        if name in new_cfg['channel_mapping']:
            bounds = ch['bounds']
            new_cfg['bounds'][name] = [float(bounds[0]), float(bounds[1])]
    
    # 5. 数据格式
    axis = old_cfg.get('axis', 'auto')
    if axis == 'channel_last':
        new_cfg['data_format'] = 'NHWC'
    elif axis == 'channel_first':
        new_cfg['data_format'] = 'NCHW'
    else:
        print(f"警告: axis={axis}，需手动确定 data_format")
        new_cfg['data_format'] = 'NHWC'  # 默认
    
    # 6. 采样参数
    old_sampling = old_cfg.get('sampling', {})
    new_cfg['sampling'] = OrderedDict()
    new_cfg['sampling']['method'] = old_sampling.get('distribution', 'uniform')
    new_cfg['sampling']['box_range'] = old_sampling.get('box_range', 0.2)
    new_cfg['sampling']['trunc_norm_std'] = old_sampling.get('trunc_norm_std', 0.1)
    new_cfg['sampling']['max_trials'] = old_sampling.get('max_trials', 10)
    new_cfg['sampling']['oversample_factor'] = old_sampling.get('oversample_factor', 3)
    new_cfg['sampling']['seed'] = old_sampling.get('seed', None)
    
    # 保存新配置
    with open(new_config_path, 'w') as f:
        yaml.dump(dict(new_cfg), f, default_flow_style=False, allow_unicode=True)
    
    print(f"✓ 转换完成: {new_config_path}")
    print(f"  成功转换 {len(new_cfg['channel_mapping'])} 个通道")

# 使用示例
convert_config(
    'configs/aug_satellite_template.yaml',
    'configs/aug_config_simple_auto.yaml'
)
```

---

## 验证转换结果

转换后，使用以下脚本验证配置是否正确：

```python
import yaml

def validate_config(config_path):
    """验证新版配置的正确性"""
    
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # 检查版本
    assert cfg['version'] == 2, "版本号应为 2"
    
    # 检查必需字段
    required = ['channel_mapping', 'dim_exponents', 'q0_extraction', 'bounds', 'data_format']
    for field in required:
        assert field in cfg, f"缺少字段: {field}"
    
    # 检查通道一致性
    channels = set(cfg['channel_mapping'].keys())
    for field in ['dim_exponents', 'q0_extraction', 'bounds']:
        assert set(cfg[field].keys()) == channels, f"{field} 的通道与 channel_mapping 不一致"
    
    # 检查量纲指数格式
    for name, exp in cfg['dim_exponents'].items():
        assert len(exp) == 4, f"{name} 的量纲指数应有 4 个元素"
    
    # 检查边界格式
    for name, bound in cfg['bounds'].items():
        assert len(bound) == 2, f"{name} 的边界应有 2 个元素"
        assert bound[0] < bound[1], f"{name} 的边界下限应小于上限"
    
    print("✓ 配置验证通过")

# 使用示例
validate_config('configs/aug_config_simple.yaml')
```

---

## 总结

**转换步骤**：
1. 提取 `indices` → `channel_mapping`
2. 提取 `dim_exponents` → `dim_exponents`
3. 提取 `reduce_spatial` → `q0_extraction`
4. 提取 `bounds` → `bounds`
5. 转换 `axis` → `data_format`
6. 转换 `distribution` → `method`

**注意事项**：
- ⚠️ 多通道聚合无法自动转换
- ⚠️ metadata 数据源无法自动转换
- ⚠️ 转换后需手动验证配置正确性
