#!/usr/bin/env python3
"""
Streamlit版本卫星组件布局软件 - 主入口
基于原有PyQt UI的完整功能重构，保持三层数据架构不变
"""

import streamlit as st
import sys
import os
from pathlib import Path

# 添加UI目录到Python路径，以便导入原有的data_bridge模块
ui_dir = Path(__file__).parent.parent / "UI"
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

# 设置页面配置
st.set_page_config(
    page_title="卫星组件布局软件",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """主函数 - Streamlit应用入口"""
    
    # 应用标题
    st.markdown('<h1 class="main-header">🛰️ 卫星组件布局与物理场预测系统</h1>', unsafe_allow_html=True)
    
    # 初始化数据管理中心
    if 'data_manager_initialized' not in st.session_state:
        initialize_data_management()
    
    # 显示系统状态
    display_system_status()
    
    # 创建三列布局，模拟原始UI的左右侧边栏+中央画布
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        st.header("📋 控制面板")
        display_left_control_panel()
    
    with col2:
        st.header("🎨 布局画布")
        display_central_canvas()
    
    with col3:
        st.header("📊 可视化控制")
        display_right_visualization_panel()

def initialize_data_management():
    """初始化数据管理中心 - 集成原有的三层数据架构"""
    try:
        # 使用数据桥接适配器
        from streamlit_data_bridge import get_streamlit_data_bridge
        
        data_bridge = get_streamlit_data_bridge()
        init_result = data_bridge.initialize_data_management()
        
        if init_result['success']:
            # 存储到session state
            st.session_state.component_manager = init_result['component_manager']
            st.session_state.data_synchronizer = init_result['data_synchronizer']
            st.session_state.data_converter = init_result['data_converter']
            st.session_state.layout_size = init_result['layout_size']
            st.session_state.scene_scale = init_result['scene_scale']
            st.session_state.data_bridge = data_bridge
            
            # 标记初始化完成
            st.session_state.data_manager_initialized = True
            
            st.success(f"✅ {init_result['message']}")
        else:
            st.error(f"❌ {init_result['message']}")
            st.error(f"错误详情: {init_result['error']}")
            
            # 显示模块状态检查
            with st.expander("🔍 模块状态检查"):
                module_status = data_bridge.validate_ui_modules()
                for module_name, status in module_status.items():
                    if status['available']:
                        st.success(f"✅ {module_name}: 可用")
                    else:
                        st.error(f"❌ {module_name}: {status['error']}")
        
    except Exception as e:
        st.error(f"❌ 数据桥接适配器初始化失败: {str(e)}")
        st.error("请检查UI_stream目录和原有UI模块的路径")

def display_system_status():
    """显示系统状态信息"""
    if 'data_manager_initialized' in st.session_state:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            # 组件数量
            try:
                components = st.session_state.data_synchronizer.get_all_components()
                component_count = len(components)
            except:
                component_count = 0
            
            st.metric("组件数量", component_count)
        
        with col2:
            # 布局域尺寸
            layout_size = st.session_state.get('layout_size', (0.1, 0.1))
            st.metric("布局域", f"{layout_size[0]}×{layout_size[1]}m")
        
        with col3:
            # 场景缩放
            scene_scale = st.session_state.get('scene_scale', 4000)
            st.metric("场景缩放", f"{scene_scale}px/m")
        
        with col4:
            # 数据状态
            st.metric("数据状态", "🟢 正常")

def display_left_control_panel():
    """显示左侧控制面板 - 模拟原始UI的左侧边栏"""
    
    # 绘制模式控制
    st.subheader("🎨 绘制模式")
    
    # 创建按钮组
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔲 矩形", key="rect_mode"):
            st.session_state.current_draw_mode = "rect"
            st.success("矩形绘制模式已激活")
        
        if st.button("⭕ 圆形", key="circle_mode"):
            st.session_state.current_draw_mode = "circle"
            st.success("圆形绘制模式已激活")
    
    with col2:
        if st.button("💊 胶囊", key="capsule_mode"):
            st.session_state.current_draw_mode = "capsule"
            st.success("胶囊绘制模式已激活")
        
        if st.button("📐 散热器", key="radiator_mode"):
            st.session_state.current_draw_mode = "radiator"
            st.success("散热器绘制模式已激活")
    
    # 传感器模式
    if st.button("🎯 传感器", key="sensor_mode"):
        st.session_state.current_draw_mode = "sensor"
        st.success("传感器放置模式已激活")
    
    # 选择模式
    if st.button("👆 选择", key="select_mode"):
        st.session_state.current_draw_mode = None
        st.success("选择模式已激活")
    
    st.markdown("---")
    
    # 组件列表
    st.subheader("📋 组件列表")
    
    try:
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        if components:
            for i, comp in enumerate(components):
                comp_type = comp.get('type', 'unknown')
                comp_id = comp.get('id', f'comp_{i}')
                center = comp.get('center', [0, 0])
                
                with st.expander(f"{comp_type} - {comp_id[:8]}", expanded=False):
                    st.write(f"**位置**: ({center[0]:.3f}, {center[1]:.3f})m")
                    
                    if comp_type in ['rect', 'circle', 'capsule']:
                        power = comp.get('power', 0)
                        st.write(f"**功率**: {power:.0f} W/m²")
                    elif comp_type == 'radiator':
                        temp = comp.get('cooling_temperature', 273)
                        st.write(f"**温度**: {temp:.0f} K")
                    elif comp_type == 'sensor':
                        temp = comp.get('temperature', 298)
                        st.write(f"**测量温度**: {temp:.1f} K")
                    
                    # 删除按钮
                    if st.button(f"🗑️ 删除", key=f"delete_{comp_id}"):
                        data_sync.handle_component_delete(comp_id)
                        st.rerun()
        else:
            st.info("暂无组件")
            
    except Exception as e:
        st.error(f"获取组件列表失败: {str(e)}")

def display_central_canvas():
    """显示中央画布 - 模拟原始UI的中央图形视图"""
    
    # 获取布局参数
    layout_size = st.session_state.get('layout_size', (0.1, 0.1))
    
    try:
        # 创建布局可视化
        import plotly.graph_objects as go
        
        fig = go.Figure()
        
        # 设置布局边界
        fig.add_shape(
            type="rect",
            x0=0, y0=0, x1=layout_size[0], y1=layout_size[1],
            line=dict(color="black", width=2),
            fillcolor="rgba(0,0,0,0)"
        )
        
        # 获取组件数据
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        # 绘制组件
        for comp in components:
            add_component_to_plot(fig, comp)
        
        # 设置图形属性
        fig.update_layout(
            title="组件布局 (物理尺寸)",
            xaxis_title="X坐标 (m)",
            yaxis_title="Y坐标 (m)",
            xaxis=dict(range=[0, layout_size[0]], constrain="domain"),
            yaxis=dict(range=[0, layout_size[1]], scaleanchor="x", scaleratio=1),
            width=600,
            height=600,
            showlegend=True
        )
        
        st.plotly_chart(fig, width='stretch')
        
    except Exception as e:
        st.error(f"画布显示失败: {str(e)}")
        st.info("请确保数据管理中心已正确初始化")

def display_right_visualization_panel():
    """显示右侧可视化控制面板 - 模拟原始UI的右侧面板"""
    
    # 场计算控制
    st.subheader("🔬 场计算")
    
    if st.button("📐 计算SDF场", key="compute_sdf"):
        st.info("SDF场计算功能请访问'场可视化'页面")
    
    if st.button("🌡️ 温度仿真", key="compute_thermal"):
        st.info("温度场仿真功能请访问'场可视化'页面")
    
    if st.button("🔄 温度重构", key="compute_reconstruction"):
        st.info("温度场重构功能请访问'场可视化'页面")
    
    st.markdown("---")
    
    # 可视化控制
    st.subheader("🎨 可视化控制")
    
    show_sdf = st.checkbox("显示SDF场", value=False)
    show_thermal = st.checkbox("显示温度场", value=False)
    show_voronoi = st.checkbox("显示泰森多边形", value=False)
    
    if show_sdf or show_thermal or show_voronoi:
        st.info("场可视化功能请访问'场可视化'页面")
    
    st.markdown("---")
    
    # 输出控制台
    st.subheader("📝 输出控制台")
    st.text_area("系统输出", value="系统就绪...", height=200, key="console_output")

def add_component_to_plot(fig, component):
    """将组件添加到Plotly图形中"""
    import plotly.graph_objects as go
    import numpy as np
    
    comp_type = component.get('type', 'unknown')
    center = component.get('center', [0, 0])
    comp_id = component.get('id', 'unknown')
    
    # 颜色映射
    colors = {
        'rect': 'blue',
        'circle': 'red', 
        'capsule': 'green',
        'radiator': 'purple',
        'sensor': 'orange'
    }
    color = colors.get(comp_type, 'gray')
    
    if comp_type == 'rect':
        width = component.get('width', 0.02)
        height = component.get('height', 0.02)
        
        fig.add_shape(
            type="rect",
            x0=center[0] - width/2, y0=center[1] - height/2,
            x1=center[0] + width/2, y1=center[1] + height/2,
            line=dict(color=color, width=2),
            fillcolor=f"rgba(0,0,255,0.3)",
            name=f"矩形_{comp_id}"
        )
        
    elif comp_type == 'circle':
        radius = component.get('radius', 0.01)
        
        # 使用scatter绘制圆形
        theta = np.linspace(0, 2*np.pi, 50)
        x_circle = center[0] + radius * np.cos(theta)
        y_circle = center[1] + radius * np.sin(theta)
        
        fig.add_trace(go.Scatter(
            x=x_circle, y=y_circle,
            mode='lines',
            line=dict(color=color, width=2),
            fill='toself',
            fillcolor=f"rgba(255,0,0,0.3)",
            name=f"圆形_{comp_id}",
            hoverinfo="name"
        ))
        
    elif comp_type == 'sensor':
        size = component.get('size', 0.003)
        
        # 使用星形标记表示传感器
        fig.add_trace(go.Scatter(
            x=[center[0]],
            y=[center[1]],
            mode='markers',
            marker=dict(
                size=size * 10000,
                color=color,
                symbol='star',
                line=dict(color='black', width=1)
            ),
            name=f"传感器_{comp_id}",
            hoverinfo="text",
            hovertext=f"传感器 {comp_id}<br>温度: {component.get('temperature', 0):.1f}K"
        ))

if __name__ == "__main__":
    main()
