# Generator.py 修改说明

## 需要修改的关键点

### 1. 在文件顶部添加导入
在现有的导入语句后添加：
```python
from .interfaces import SampleDefinition
```

### 2. 修改 `_generate_layout` 方法

在该方法的末尾，布局生成完成后，立即添加求解器参数生成和 JSON 保存逻辑：

```python
def _generate_layout(self, sample_idx: int) -> Optional[LayoutResult]:
    # ... 现有的布局生成代码 ...
    
    # 新增：在布局生成完成后，立即生成求解器参数
    if layout_result and layout_result.success:
        try:
            # 生成随机求解器参数
            boundary_temp = random.uniform(
                self.config.solver.boundary_temperature_range[0],
                self.config.solver.boundary_temperature_range[1]
            )
            thermal_cond = random.uniform(
                self.config.solver.thermal_conductivity_range[0],
                self.config.solver.thermal_conductivity_range[1]
            )
            
            # 创建完整的样本定义
            sample_def = SampleDefinition(
                sample_id=sample_idx,
                layout_domain=layout_result.layout_domain,
                components=layout_result.components,
                cooling_lines=layout_result.cooling_lines,
                solver_config={
                    "mesh_size": list(self.config.solver.mesh_size),
                    "boundary_temperature": boundary_temp,
                    "thermal_conductivity": thermal_cond,
                    "numerical_tolerance": self.config.solver.numerical_tolerance
                }
            )
            
            # 保存完整定义到JSON
            sample_dir = self.layout_dir / f"sample_{sample_idx:04d}"
            sample_def.to_json(str(sample_dir / "sample_definition.json"))
            
            logger.info(f"Sample {sample_idx}: Saved complete definition with solver params "
                       f"(T={boundary_temp:.2f}K, kappa={thermal_cond:.3f}W/(m·K))")
        except Exception as e:
            logger.error(f"Sample {sample_idx}: Failed to save sample definition: {e}")
    
    return layout_result
```

### 3. 修改 `_generate_temperature` 方法

将原来的随机参数生成部分改为从 JSON 读取：

原来的代码（大约在320-337行）：
```python
# 生成随机参数
boundary_temp = random.uniform(
    self.config.solver.boundary_temperature_range[0],
    self.config.solver.boundary_temperature_range[1]
)
thermal_cond = random.uniform(
    self.config.solver.thermal_conductivity_range[0],
    self.config.solver.thermal_conductivity_range[1]
)

# 创建求解器配置
solver_config = SolverConfigBase(
    layout_domain=layout_data.layout_domain,
    mesh_size=self.config.solver.mesh_size,
    boundary_temperature=boundary_temp,
    thermal_conductivity=thermal_cond,
    tolerance=self.config.solver.numerical_tolerance
)
```

改为：
```python
# 从 sample_definition.json 读取已确定的参数（不再随机生成）
sample_dir = self.layout_dir / f"sample_{sample_idx:04d}"
json_file = sample_dir / "sample_definition.json"

if json_file.exists():
    # 从JSON读取参数
    sample_def = SampleDefinition.from_json(str(json_file))
    boundary_temp = sample_def.solver_config["boundary_temperature"]
    thermal_cond = sample_def.solver_config["thermal_conductivity"]
    logger.info(f"Sample {sample_idx}: Loaded solver params from JSON "
               f"(T={boundary_temp:.2f}K, kappa={thermal_cond:.3f}W/(m·K))")
else:
    # 兼容：如果JSON不存在，回退到随机生成（用于向后兼容）
    logger.warning(f"Sample {sample_idx}: sample_definition.json not found, using random params")
    boundary_temp = random.uniform(
        self.config.solver.boundary_temperature_range[0],
        self.config.solver.boundary_temperature_range[1]
    )
    thermal_cond = random.uniform(
        self.config.solver.thermal_conductivity_range[0],
        self.config.solver.thermal_conductivity_range[1]
    )

# 创建求解器配置（使用已确定的参数）
solver_config = SolverConfigBase(
    layout_domain=layout_data.layout_domain,
    mesh_size=self.config.solver.mesh_size,
    boundary_temperature=boundary_temp,
    thermal_conductivity=thermal_cond,
    tolerance=self.config.solver.numerical_tolerance
)
```

### 4. 更新 `_save_sample_data` 方法（可选）

可以在保存样本数据时更新 sample_definition.json 的创建时间或添加计算结果的元数据（但不包含大型数组）：

```python
# 在保存 temperature.npy 和 heat_source.npy 后
# 可选：更新JSON文件添加计算完成的元数据
sample_dir = self.final_dir / f"sample_{sample_idx:04d}"
json_file = sample_dir / "sample_definition.json"

if json_file.exists():
    try:
        sample_def = SampleDefinition.from_json(str(json_file))
        # 可以添加计算完成标记或其他元数据（如果需要）
        # sample_def.computation_completed = True
        # sample_def.to_json(str(json_file))
    except Exception as e:
        logger.warning(f"Failed to update sample definition: {e}")
```

## 关键设计理念

1. **在布局阶段确定所有参数**：所有随机性（包括求解器参数）在布局阶段就确定
2. **sample_definition.json是单一真相源**：仅凭此文件即可重现所有计算
3. **温度场计算变成纯执行**：不做任何决策，只从JSON读取并执行
4. **向后兼容**：如果JSON不存在，回退到旧的随机生成方式

## 实施步骤

1. 先在 `_generate_layout` 末尾添加 JSON 保存逻辑
2. 修改 `_generate_temperature` 从 JSON 读取参数
3. 测试完整流程确保工作正常

