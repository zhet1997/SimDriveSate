# 安装指南 - 2D Satellite Layout Visualization

本文档提供详细的安装说明，包括不同使用场景的依赖配置。

## 🔧 系统要求

- **Python**: 3.8+ (推荐 3.9-3.13)
- **操作系统**: Windows 10+, macOS 10.15+, Linux (Ubuntu 18.04+)
- **内存**: 最少 4GB RAM (推荐 8GB+)
- **存储**: 至少 2GB 可用空间

## 📦 安装选项

### 选项 1: 基础安装 (仅GUI功能)

适用于只需要界面绘制和基本SDF计算的用户：

```bash
# 克隆仓库
git clone <repository-url>
cd 2d-satellite-layout

# 安装基础依赖
pip install PyQt6>=6.4.0 numpy>=1.21.0 scipy>=1.7.0 matplotlib>=3.5.0 PyYAML>=6.0
```

### 选项 2: 完整安装 (包含POD功能)

适用于需要POD温度场预测功能的用户：

```bash
# 安装完整依赖
pip install -r requirements.txt
```

### 选项 3: 开发环境安装

适用于开发者和贡献者：

```bash
# 安装完整依赖
pip install -r requirements.txt

# 安装开发工具 (可选)
pip install pytest pytest-qt black flake8 isort mypy
```

## 🚀 启动应用

```bash
cd UI
python run_app.py
```

## 🔬 高级功能安装

### FEniCS/DOLFINx (精确热仿真)

用于高精度有限元热仿真：

```bash
# 使用conda安装 (推荐)
conda install -c conda-forge fenics-dolfinx

# 或使用pip (可能需要额外配置)
pip install fenics-dolfinx[all]
```

### PyTorch (深度学习模型)

用于U-Net等神经网络模型：

```bash
# CPU版本
pip install torch torchvision

# GPU版本 (CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 🐛 常见问题

### PyQt6 安装问题

**问题**: `ImportError: No module named 'PyQt6'`

**解决方案**:
```bash
# 确保pip是最新版本
pip install --upgrade pip

# 重新安装PyQt6
pip uninstall PyQt6
pip install PyQt6
```

### FEniCS 安装问题

**问题**: DOLFINx 安装失败

**解决方案**:
```bash
# 使用conda环境 (推荐)
conda create -n satellite-layout python=3.9
conda activate satellite-layout
conda install -c conda-forge fenics-dolfinx
pip install -r requirements.txt
```

### 内存不足问题

**问题**: POD模型加载时内存不足

**解决方案**:
- 确保至少有 4GB 可用内存
- 关闭其他大型应用程序
- 考虑使用更小的网格尺寸

### 模型文件缺失

**问题**: `POD模型文件未找到`

**解决方案**:
```bash
# 检查results目录是否存在POD模型
ls results/run_*/pod_model.pkl

# 如果没有模型文件，需要先训练模型
cd pod_simple
python train.py
```

## 📋 依赖说明

### 必需依赖
- **PyQt6**: GUI框架
- **numpy**: 数值计算
- **scipy**: 科学计算
- **matplotlib**: 数据可视化
- **PyYAML**: 配置文件处理

### POD功能依赖
- **scikit-learn**: 机器学习算法
- **pandas**: 数据处理
- **pymoo**: 优化算法

### 可选依赖
- **dolfinx**: 有限元求解器
- **torch**: 深度学习框架
- **pytest**: 单元测试

## 🔍 验证安装

运行以下命令验证安装是否成功：

```bash
cd 2d-satellite-layout
python -c "
import PyQt6.QtCore
import numpy as np
import scipy
import matplotlib
import yaml
print('✅ 基础依赖安装成功')

try:
    import sklearn
    import pandas
    import pymoo
    print('✅ POD功能依赖安装成功')
except ImportError as e:
    print(f'⚠️  POD功能依赖缺失: {e}')

try:
    import dolfinx
    print('✅ FEniCS安装成功')
except ImportError:
    print('ℹ️  FEniCS未安装 (可选)')
"
```

## 💡 性能优化建议

1. **使用conda环境**: 推荐使用conda管理依赖，特别是科学计算包
2. **SSD存储**: 使用SSD可以显著提升模型加载速度
3. **内存配置**: 确保有足够内存运行POD模型 (推荐8GB+)
4. **Python版本**: 使用Python 3.9-3.11获得最佳兼容性

## 🆘 获取帮助

如果遇到安装问题，请：

1. 检查Python版本是否符合要求
2. 确保pip是最新版本
3. 尝试在虚拟环境中安装
4. 查看错误日志获取详细信息
5. 提交Issue并附上完整的错误信息
