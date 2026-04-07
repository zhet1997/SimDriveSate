# 优化模块结构说明

## 概述

优化模块位于 `simdrivesate/optimization/`，实现了基于 pymoo 的布局优化框架，用于卫星部件的热管理优化。

## 模块文件清单

### 1. `__init__.py`
包初始化文件，导出核心接口。

**导出类：**
- `OptimizationConfig`, `SymmetryRule`, `ComponentGroup`
- `ParameterMapper`
- `CollisionDetector`, `ShapeDistance`
- `ConstraintEvaluator`
- `ObjectiveEvaluator`
- `LayoutOptimizationProblem`
- `LayoutOptimizer`, `OptimizationResult`

### 2. `config.py`
配置定义模块。

**类：**
- `SymmetryRule`: 对称性规则（元件组排序规则）
- `ComponentGroup`: 元件组配置（形状、数量、参数范围）
- `OptimizationConfig`: 优化配置主类
  - 支持从 YAML 加载配置
  - 验证配置有效性

### 3. `param_mapping.py`
参数映射模块。

**类：**
- `ParameterMapper`: 设计变量与物理参数的双向映射
  - `decode()`: [0,1]^D → 元件参数列表
  - `encode()`: 元件参数列表 → [0,1]^D
  - `apply_symmetry_canonicalization()`: 对称性规范化排序
  - 边界安全化：确保元件不超出布局域

### 4. `collision_detector.py`
碰撞检测模块。

**类：**
- `ShapeDistance`: 形状间距离和侵入深度计算工具
  - 支持所有形状对的精确侵入深度计算
  - `dispatch_penetration()`: 自动调度
  
- `CollisionDetector`: 两段式碰撞检测器
  - `broad_phase()`: 粗检（外接圆）
  - `narrow_phase()`: 精检（侵入深度）

### 5. `constraints.py`
约束评估模块。

**类：**
- `ConstraintEvaluator`: 约束评估器
  - 几何碰撞约束（总侵入深度）
  - 对称性约束（排序规则违反量）

### 6. `objectives.py`
目标函数评估模块。

**类：**
- `ObjectiveEvaluator`: 目标评估器
  - 集成热仿真求解器
  - 生成 `sample_define.json`
  - 调用 `solve_from_definition_file()`
  - 提取温度标量指标（最大值、均值、标准差等）

### 7. `pymoo_problem.py`
pymoo 问题定义模块。

**类：**
- `LayoutOptimizationProblem`: 继承 `pymoo.core.problem.Problem`
  - `_evaluate()`: 评估接口（解码→规范化→约束→目标）
  - 支持批量评估

**函数：**
- `create_initial_population()`: 生成初始种群

### 8. `optimizer.py`
优化器接口模块。

**类：**
- `OptimizationResult`: 结果容器
  - 最优解、帕累托前沿、收敛历史
  - 保存为 JSON

- `LayoutOptimizer`: 高级优化器接口
  - 从配置文件初始化
  - 自动构建所有子模块
  - 执行优化并保存结果

### 9. `visualizer.py`
可视化模块。

**函数：**
- `plot_layout()`: 绘制布局图
- `plot_convergence()`: 绘制收敛曲线
- `plot_pareto_front()`: 绘制帕累托前沿
- `plot_constraint_violations()`: 绘制约束违反统计
- `plot_temperature_overlay()`: 温度场叠加布局图

**类：**
- `OptimizationMonitor`: 实时监控类（预留）

## 配置文件

### `configs/optimization_example.yaml`
示例配置文件，定义：
- 优化算法参数（NSGA2, 种群大小, 迭代数）
- 布局域和网格
- 元件组定义（形状、数量、参数范围）
- 对称性规则
- 冷却线配置
- 求解器配置
- 目标函数
- 约束权重

## 使用流程

### 1. 基本使用
```python
from simdrivesate.optimization import LayoutOptimizer

# 从配置文件初始化
optimizer = LayoutOptimizer("configs/optimization_example.yaml")

# 设置优化问题
optimizer.setup()

# 运行优化
result = optimizer.run()

# 保存结果
optimizer.save_result("./output")
```

### 2. 手动构建
```python
from simdrivesate.optimization import (
    OptimizationConfig,
    ParameterMapper,
    CollisionDetector,
    ConstraintEvaluator,
    ObjectiveEvaluator,
    LayoutOptimizationProblem
)

# 加载配置
config = OptimizationConfig.from_yaml("config.yaml")

# 构建各模块
param_mapper = ParameterMapper(config, config.component_groups)
collision_detector = CollisionDetector(tolerance=1e-8)
constraint_eval = ConstraintEvaluator(config, collision_detector)
objective_eval = ObjectiveEvaluator(config, config.solver_config)

# 构建优化问题
problem = LayoutOptimizationProblem(
    config, 
    param_mapper, 
    objective_eval, 
    constraint_eval,
    config.cooling_lines
)

# 使用pymoo算法求解
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

algorithm = NSGA2(pop_size=100)
res = minimize(problem, algorithm, termination=('n_gen', 200))
```

## 评估流程

```
设计向量 u ∈ [0,1]^D
    ↓
decode (ParameterMapper)
    ↓
元件参数列表
    ↓
apply_symmetry_canonicalization
    ↓
规范化元件参数
    ↓
┌─────────────────┬──────────────────┐
│                 │                  │
约束评估          目标评估
(ConstraintEval)  (ObjectiveEval)
│                 │
碰撞检测          生成 sample_def
对称性检查        调用热仿真求解器
│                 提取温度指标
│                 │
└─────────────────┴──────────────────┘
                  ↓
        返回目标值和约束值给pymoo
```

## 关键技术特性

### 1. 对称性消解
- 通过排序约束消除可互换元件的等价解
- 在约束评估阶段实现（非 Repair 算子）
- 减少搜索空间，提升优化效率

### 2. 两段式碰撞检测
- 粗检：外接圆快速过滤
- 精检：精确侵入深度计算
- 支持所有形状对（矩形、圆形、胶囊）

### 3. 热仿真集成
- 调用现有求解器 `solve_from_definition_file()`
- 自动生成 `SampleDefinition`
- 提取标量温度指标作为优化目标

### 4. 边界安全化
- 参数映射阶段确保元件在域内
- 考虑元件尺寸自动调整有效活动范围

## 实现状态

**当前状态：** 骨架完成 ✓

所有模块、类、函数的签名和文档注释已创建，具体算法逻辑待实现。

**下一步实现优先级：**
1. `config.py` - 配置加载和验证
2. `param_mapping.py` - 参数映射和解码
3. `collision_detector.py` - 碰撞检测算法
4. `constraints.py` - 约束评估
5. `objectives.py` - 目标评估
6. `pymoo_problem.py` - pymoo接口
7. `optimizer.py` - 优化器主流程
8. `visualizer.py` - 可视化功能

## 测试建议

### 单元测试
- 参数映射的双向转换
- 各形状对的侵入深度计算
- 对称性规范化排序
- 约束计算准确性

### 集成测试
- 完整评估流程
- 与热仿真求解器的集成
- 优化循环收敛性

### 回归测试
- 已知最优解的简单问题
- 对称性消解效果验证

