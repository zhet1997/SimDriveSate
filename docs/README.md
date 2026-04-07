# SimDriveSate 项目说明

## 项目简介
热传导仿真数据集生成工具，支持布局生成、求解、预处理、打包、增强和分析。

## 核心功能
- **数据生成**: 随机布局 + FEniCSx求解
- **数据打包**: H5/MAT格式，支持自定义通道
- **数据增强**: 基于物理约束的量纲变换
- **数据分析**: t-SNE可视化，统计对比

## 快速使用

### 1. 生成数据
```bash
python scripts/generate_data.py --samples 1000 --output ./data
```

### 2. 打包数据
```bash
python scripts/package_dataset.py -i ./data/samples -o ./packaged --preprocess
```

### 3. 数据增强
```bash
python scripts/augment_dataset.py -i ./data/samples -o ./augmented --n-coefficients 10
```

### 4. 数据分析
```bash
python scripts/analyze_dataset.py --dataset1 ./data --dataset2 ./augmented --output ./analysis
```

## 数据格式
- **输入**: `sample_XXXX/sample_definition.json` + `.npy`文件
- **输出**: H5格式 `(N, 256, 256, 6)` inputs + `(N, 256, 256, 1)` outputs

## 模块结构
```
simdrivesate/
├── data_generation/    # 数据生成
├── solver/            # 求解器
├── utils/             # 工具函数
├── analysis/          # 数据分析
└── augmentation/      # 数据增强
```

## 依赖
- Python 3.8+
- FEniCSx, NumPy, H5Py, SciPy, Matplotlib