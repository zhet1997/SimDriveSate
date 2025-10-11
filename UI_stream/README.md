# 卫星组件布局软件 - Streamlit版本

基于原有PyQt UI的完整功能重构，采用Streamlit提供现代化的Web界面，同时完全保持原有的三层数据架构和计算后端。

## 🚀 快速开始

### 1. 安装依赖

```bash
cd UI_stream
pip install -r requirements.txt
```

### 2. 启动应用

```bash
# 方式1: 使用启动脚本
python run_streamlit.py

# 方式2: 直接使用streamlit命令
streamlit run main.py
```

### 3. 访问应用

应用启动后会自动在浏览器中打开，默认地址为: http://localhost:8501

**WSL用户注意**: 启动脚本已配置网络绑定到 `0.0.0.0`，可直接在Windows浏览器中访问 `http://localhost:8501`

## 📋 功能特性

### 🏠 组件布局管理
- ✅ 支持5种组件类型（矩形、圆形、胶囊、散热器、传感器）
- ✅ 表单化组件参数输入
- ✅ 实时布局可视化（Plotly交互式图表，传感器用星形标记）
- ✅ 组件属性编辑和删除
- ✅ 基于物理数据中心的统一管理

### 📊 场可视化与计算
- ✅ SDF场计算与显示
- ✅ 温度场仿真
- ✅ POD温度预测
- ✅ 泰森多边形区域划分
- ✅ 温度场重构（基于传感器数据）
- ✅ 交互式热力图显示

### 📁 数据管理
- ✅ JSON文件加载和保存
- ✅ 批量组件数据编辑
- ✅ 数据验证和完整性检查
- ✅ 组件分布统计分析
- ✅ 完全兼容原版JSON格式

### ⚙️ 系统设置
- ✅ 布局域参数配置
- ✅ 计算参数调整
- ✅ 可视化选项设置
- ✅ 系统状态监控

## 🏗️ 技术架构

### 数据管理架构（完全保持原版）
```
物理数据层 (ComponentManager) 
    ↕️ 
UI显示数据层 (DataConverter)
    ↕️
JSON存储数据层 (JSON Handler)
```

### 核心组件
- **主应用**: `main.py` - Streamlit多页面应用入口
- **组件布局**: `pages/1_component_layout.py` - 组件管理界面
- **场可视化**: `pages/2_field_visualization.py` - 计算和可视化
- **数据管理**: `pages/3_data_management.py` - 文件操作和批量编辑
- **系统设置**: `pages/4_system_settings.py` - 参数配置

### 后端集成
- **数据桥接**: 完全复用 `../UI/data_bridge/` 模块
- **计算后端**: 直接集成 `../UI/backends/` 模块
- **坐标转换**: 保持米↔像素的精确转换逻辑

## 🔄 数据流程

### 组件操作流程
```
用户表单输入 → 数据验证 → ComponentManager存储 → DataSynchronizer同步 → UI自动刷新
```

### 计算流程
```
物理数据 → 后端计算 → 结果缓存 → Plotly可视化显示
```

### 文件操作流程
```
JSON文件 ↔ 物理数据格式 ↔ ComponentManager ↔ UI显示格式
```

## 📊 与原版对比

| 功能 | PyQt版本 | Streamlit版本 | 状态 |
|------|----------|---------------|------|
| 组件绘制 | 拖拽绘制 | 表单输入 | ✅ 完成 |
| 数据管理 | 三层架构 | 三层架构 | ✅ 完全保持 |
| 场计算 | 后端集成 | 后端集成 | ✅ 直接复用 |
| 文件操作 | JSON兼容 | JSON兼容 | ✅ 格式一致 |
| 可视化 | QGraphics | Plotly | ✅ Web友好 |
| 部署方式 | 桌面应用 | Web应用 | ✅ 云端部署 |

## 🛠️ 开发说明

### 目录结构
```
UI_stream/
├── main.py              # 主应用入口
├── pages/               # 页面模块
│   ├── 1_component_layout.py
│   ├── 2_field_visualization.py
│   ├── 3_data_management.py
│   └── 4_system_settings.py
├── run_streamlit.py     # 启动脚本
├── requirements.txt     # 依赖列表
└── README.md           # 说明文档
```

### 关键设计原则
1. **数据一致性**: 完全保持原有的三层数据架构
2. **后端复用**: 直接集成现有计算模块，确保计算精度
3. **格式兼容**: JSON文件格式与原版完全兼容
4. **Web友好**: 利用Streamlit特性提供现代化界面

### 扩展开发
- 添加新页面: 在 `pages/` 目录下创建新的 `.py` 文件
- 集成新后端: 在 `pages/2_field_visualization.py` 中添加计算函数
- 自定义可视化: 修改Plotly图表配置

## 🐛 故障排除

### 常见问题

1. **数据管理中心初始化失败**
   - 检查 `../UI/` 目录是否存在
   - 确保原有模块路径正确

2. **计算失败**
   - 检查组件数据格式
   - 确认后端模块可用性

3. **可视化显示异常**
   - 检查数据类型和格式
   - 确认Plotly版本兼容性

### 调试模式
在 `main.py` 中设置调试选项:
```python
st.set_page_config(
    page_title="卫星组件布局软件",
    layout="wide",
    initial_sidebar_state="expanded"
)
```

## 📝 更新日志

### v1.0.0 (2024-01-XX)
- ✅ 完成基础多页面架构
- ✅ 集成原有三层数据管理
- ✅ 实现组件布局功能
- ✅ 集成场计算和可视化
- ✅ 完成文件操作功能
- ✅ 添加系统设置界面

## 🤝 贡献指南

1. 保持数据架构一致性
2. 确保与原版功能对等
3. 遵循Streamlit最佳实践
4. 添加适当的错误处理

## 📄 许可证

与原项目保持一致的许可证。
