"""
系统设置页面 - Streamlit版本
负责布局参数、计算参数和可视化选项的配置
"""

import streamlit as st
import sys
import os
from pathlib import Path

# 添加UI目录到Python路径
ui_dir = Path(__file__).parent.parent.parent / "UI"
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

def main():
    """系统设置页面主函数"""
    st.title("⚙️ 系统设置")
    
    # 检查数据管理中心是否已初始化
    if 'data_manager_initialized' not in st.session_state:
        st.error("❌ 数据管理中心未初始化，请先访问主页面")
        return
    
    # 创建标签页
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏗️ 布局参数", 
        "🔬 计算参数", 
        "🎨 可视化设置",
        "📊 系统信息"
    ])
    
    with tab1:
        layout_settings_panel()
    
    with tab2:
        computation_settings_panel()
    
    with tab3:
        visualization_settings_panel()
    
    with tab4:
        system_info_panel()

def layout_settings_panel():
    """布局参数设置面板"""
    st.header("🏗️ 布局域参数")
    
    # 获取当前布局参数
    current_layout_size = st.session_state.get('layout_size', (0.1, 0.1))
    current_scene_scale = st.session_state.get('scene_scale', 4000)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("布局域尺寸")
        
        # 布局域宽度
        layout_width = st.number_input(
            "布局域宽度 (m)",
            value=current_layout_size[0],
            min_value=0.01,
            max_value=1.0,
            step=0.01,
            format="%.3f",
            help="卫星组件布局的物理宽度"
        )
        
        # 布局域高度
        layout_height = st.number_input(
            "布局域高度 (m)",
            value=current_layout_size[1],
            min_value=0.01,
            max_value=1.0,
            step=0.01,
            format="%.3f",
            help="卫星组件布局的物理高度"
        )
        
        # 预设尺寸快速选择
        st.subheader("预设尺寸")
        preset_sizes = {
            "微型卫星 (10cm×10cm)": (0.1, 0.1),
            "小型卫星 (20cm×20cm)": (0.2, 0.2),
            "中型卫星 (50cm×50cm)": (0.5, 0.5),
            "大型卫星 (1m×1m)": (1.0, 1.0)
        }
        
        selected_preset = st.selectbox(
            "选择预设尺寸",
            options=list(preset_sizes.keys()),
            index=0
        )
        
        if st.button("应用预设尺寸"):
            new_size = preset_sizes[selected_preset]
            st.session_state.layout_size = new_size
            st.success(f"✅ 布局域尺寸已设置为 {new_size[0]}m × {new_size[1]}m")
            st.rerun()
    
    with col2:
        st.subheader("场景缩放参数")
        
        # 场景缩放比例
        scene_scale = st.number_input(
            "场景缩放 (像素/米)",
            value=current_scene_scale,
            min_value=1000,
            max_value=10000,
            step=500,
            help="物理尺寸到像素的转换比例，影响显示精度"
        )
        
        # 网格间隔
        try:
            from ui.common import GRID_INTERVAL_METERS
            current_grid_interval = GRID_INTERVAL_METERS
        except:
            current_grid_interval = 0.01
        
        grid_interval = st.number_input(
            "网格间隔 (m)",
            value=current_grid_interval,
            min_value=0.001,
            max_value=0.1,
            step=0.001,
            format="%.3f",
            help="网格线的物理间隔"
        )
        
        # 显示计算信息
        st.subheader("计算信息")
        st.info(f"""
        **当前配置:**
        - 布局域: {layout_width:.3f}m × {layout_height:.3f}m
        - 布局面积: {layout_width * layout_height:.6f} m²
        - 场景缩放: {scene_scale} px/m
        - 像素尺寸: {int(layout_width * scene_scale)} × {int(layout_height * scene_scale)} px
        - 网格数量: {int(layout_width / grid_interval)} × {int(layout_height / grid_interval)}
        """)
    
    # 应用设置按钮
    if st.button("💾 应用布局设置", type="primary"):
        # 更新session state
        st.session_state.layout_size = (layout_width, layout_height)
        st.session_state.scene_scale = scene_scale
        
        # 更新数据转换器
        try:
            data_converter = st.session_state.data_converter
            data_converter.scene_scale = scene_scale
            st.success("✅ 布局参数已更新")
        except Exception as e:
            st.error(f"❌ 更新失败: {str(e)}")

def computation_settings_panel():
    """计算参数设置面板"""
    st.header("🔬 计算参数配置")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("热仿真参数")
        
        # 默认边界温度
        boundary_temp = st.number_input(
            "默认边界温度 (K)",
            value=st.session_state.get('default_boundary_temp', 298.0),
            min_value=200.0,
            max_value=400.0,
            step=1.0,
            help="热仿真的边界条件温度"
        )
        
        # 热导率
        thermal_conductivity = st.number_input(
            "热导率 (W/m·K)",
            value=st.session_state.get('thermal_conductivity', 100.0),
            min_value=0.1,
            max_value=1000.0,
            step=1.0,
            help="材料的热导率"
        )
        
        # 网格分辨率
        default_grid_resolution = st.slider(
            "默认网格分辨率",
            min_value=32,
            max_value=512,
            value=st.session_state.get('default_grid_resolution', 128),
            step=32,
            help="计算网格的分辨率，影响计算精度和速度"
        )
        
        st.subheader("SDF参数")
        
        # SDF网格倍数
        sdf_multiplier = st.slider(
            "SDF网格倍数",
            min_value=1,
            max_value=10,
            value=st.session_state.get('sdf_grid_multiplier', 5),
            help="SDF计算网格相对于基础网格的倍数"
        )
    
    with col2:
        st.subheader("POD预测参数")
        
        # POD模型路径
        pod_model_path = st.text_input(
            "POD模型路径",
            value=st.session_state.get('pod_model_path', ''),
            help="POD模型文件的路径"
        )
        
        # POD缩放器路径
        pod_scaler_path = st.text_input(
            "POD缩放器路径",
            value=st.session_state.get('pod_scaler_path', ''),
            help="POD数据缩放器文件的路径"
        )
        
        st.subheader("重构参数")
        
        # 默认重构方法
        reconstruction_method = st.selectbox(
            "默认重构方法",
            ["voronoi", "kriging", "rbf"],
            index=0,
            format_func=lambda x: {
                "voronoi": "泰森多边形插值",
                "kriging": "克里金插值",
                "rbf": "径向基函数插值"
            }[x]
        )
        
        # 插值半径
        interpolation_radius = st.number_input(
            "插值影响半径 (m)",
            value=st.session_state.get('interpolation_radius', 0.02),
            min_value=0.001,
            max_value=0.1,
            step=0.001,
            format="%.3f",
            help="插值方法的影响半径"
        )
    
    # 应用计算参数
    if st.button("💾 应用计算参数", type="primary"):
        # 更新session state
        st.session_state.default_boundary_temp = boundary_temp
        st.session_state.thermal_conductivity = thermal_conductivity
        st.session_state.default_grid_resolution = default_grid_resolution
        st.session_state.sdf_grid_multiplier = sdf_multiplier
        st.session_state.pod_model_path = pod_model_path
        st.session_state.pod_scaler_path = pod_scaler_path
        st.session_state.reconstruction_method = reconstruction_method
        st.session_state.interpolation_radius = interpolation_radius
        
        st.success("✅ 计算参数已更新")

def visualization_settings_panel():
    """可视化设置面板"""
    st.header("🎨 可视化设置")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("颜色配置")
        
        # 组件颜色设置
        st.write("**组件颜色**")
        rect_color = st.color_picker("矩形组件", value="#0000FF", help="矩形组件的显示颜色")
        circle_color = st.color_picker("圆形组件", value="#FF0000", help="圆形组件的显示颜色")
        capsule_color = st.color_picker("胶囊组件", value="#00FF00", help="胶囊组件的显示颜色")
        radiator_color = st.color_picker("散热器", value="#800080", help="散热器的显示颜色")
        
        # 场可视化颜色映射
        st.write("**场可视化颜色映射**")
        sdf_colormap = st.selectbox(
            "SDF场颜色映射",
            ["RdBu_r", "viridis", "plasma", "coolwarm", "jet"],
            index=0
        )
        
        thermal_colormap = st.selectbox(
            "温度场颜色映射",
            ["Hot", "inferno", "plasma", "viridis", "coolwarm"],
            index=0
        )
    
    with col2:
        st.subheader("显示选项")
        
        # 显示网格
        show_grid = st.checkbox(
            "显示网格线",
            value=st.session_state.get('show_grid', True),
            help="在布局可视化中显示网格线"
        )
        
        # 显示坐标轴
        show_axes = st.checkbox(
            "显示坐标轴",
            value=st.session_state.get('show_axes', True),
            help="显示坐标轴标签"
        )
        
        # 显示组件标签
        show_labels = st.checkbox(
            "显示组件标签",
            value=st.session_state.get('show_labels', True),
            help="显示组件的功率/温度标签"
        )
        
        # 透明度设置
        component_alpha = st.slider(
            "组件透明度",
            min_value=0.1,
            max_value=1.0,
            value=st.session_state.get('component_alpha', 0.7),
            step=0.1,
            help="组件填充的透明度"
        )
        
        field_alpha = st.slider(
            "场透明度",
            min_value=0.1,
            max_value=1.0,
            value=st.session_state.get('field_alpha', 0.8),
            step=0.1,
            help="场可视化的透明度"
        )
        
        st.subheader("图像设置")
        
        # 图像尺寸
        image_width = st.number_input(
            "图像宽度 (px)",
            value=st.session_state.get('image_width', 600),
            min_value=400,
            max_value=1200,
            step=50
        )
        
        image_height = st.number_input(
            "图像高度 (px)",
            value=st.session_state.get('image_height', 600),
            min_value=400,
            max_value=1200,
            step=50
        )
    
    # 应用可视化设置
    if st.button("💾 应用可视化设置", type="primary"):
        # 更新session state
        st.session_state.rect_color = rect_color
        st.session_state.circle_color = circle_color
        st.session_state.capsule_color = capsule_color
        st.session_state.radiator_color = radiator_color
        st.session_state.sdf_colormap = sdf_colormap
        st.session_state.thermal_colormap = thermal_colormap
        st.session_state.show_grid = show_grid
        st.session_state.show_axes = show_axes
        st.session_state.show_labels = show_labels
        st.session_state.component_alpha = component_alpha
        st.session_state.field_alpha = field_alpha
        st.session_state.image_width = image_width
        st.session_state.image_height = image_height
        
        st.success("✅ 可视化设置已更新")

def system_info_panel():
    """系统信息面板"""
    st.header("📊 系统信息")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("运行环境")
        
        # Python版本
        import sys
        st.write(f"**Python版本:** {sys.version}")
        
        # Streamlit版本
        st.write(f"**Streamlit版本:** {st.__version__}")
        
        # 依赖库版本
        try:
            import numpy as np
            st.write(f"**NumPy版本:** {np.__version__}")
        except ImportError:
            st.write("**NumPy:** 未安装")
        
        try:
            import plotly
            st.write(f"**Plotly版本:** {plotly.__version__}")
        except ImportError:
            st.write("**Plotly:** 未安装")
        
        try:
            import pandas as pd
            st.write(f"**Pandas版本:** {pd.__version__}")
        except ImportError:
            st.write("**Pandas:** 未安装")
    
    with col2:
        st.subheader("数据管理状态")
        
        if 'data_manager_initialized' in st.session_state:
            st.success("✅ 数据管理中心已初始化")
            
            # 组件统计
            try:
                data_sync = st.session_state.data_synchronizer
                components = data_sync.get_all_components()
                st.write(f"**当前组件数量:** {len(components)}")
                
                # 组件类型统计
                type_counts = {}
                for comp in components:
                    comp_type = comp.get('type', 'unknown')
                    type_counts[comp_type] = type_counts.get(comp_type, 0) + 1
                
                if type_counts:
                    st.write("**组件类型分布:**")
                    for comp_type, count in type_counts.items():
                        st.write(f"- {comp_type}: {count}个")
                
            except Exception as e:
                st.error(f"获取组件信息失败: {str(e)}")
        else:
            st.error("❌ 数据管理中心未初始化")
    
    # 系统状态检查
    st.subheader("🔧 系统状态检查")
    
    # 检查原有UI模块可用性
    ui_modules_status = check_ui_modules()
    
    for module_name, status in ui_modules_status.items():
        if status['available']:
            st.success(f"✅ {module_name}: 可用")
        else:
            st.error(f"❌ {module_name}: {status['error']}")
    
    # 内存使用情况
    try:
        import psutil
        memory_info = psutil.virtual_memory()
        st.subheader("💾 内存使用情况")
        st.write(f"**总内存:** {memory_info.total / (1024**3):.2f} GB")
        st.write(f"**已用内存:** {memory_info.used / (1024**3):.2f} GB")
        st.write(f"**内存使用率:** {memory_info.percent:.1f}%")
    except ImportError:
        st.info("psutil未安装，无法显示内存信息")
    
    # 清理缓存按钮
    if st.button("🧹 清理缓存", help="清理Streamlit缓存和计算结果"):
        # 清理计算结果缓存
        cache_keys = ['sdf_field', 'thermal_field', 'pod_field', 'voronoi_field']
        for key in cache_keys:
            if key in st.session_state:
                del st.session_state[key]
        
        st.success("✅ 缓存已清理")
        st.rerun()

def check_ui_modules():
    """检查原有UI模块的可用性"""
    modules_to_check = {
        "数据桥接模块": "data_bridge",
        "组件管理器": "data_bridge.component_manager",
        "数据同步器": "data_bridge.data_synchronizer",
        "数据转换器": "data_bridge.data_converter",
        "后端接口": "backends.interfaces",
        "UI共享模块": "ui.common"
    }
    
    status = {}
    
    for module_name, module_path in modules_to_check.items():
        try:
            __import__(module_path)
            status[module_name] = {'available': True, 'error': None}
        except ImportError as e:
            status[module_name] = {'available': False, 'error': str(e)}
        except Exception as e:
            status[module_name] = {'available': False, 'error': f"其他错误: {str(e)}"}
    
    return status

if __name__ == "__main__":
    main()
