"""
组件布局页面 - Streamlit版本
负责组件的添加、编辑、删除和可视化显示
完全基于原有的三层数据架构
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# 添加UI目录到Python路径
ui_dir = Path(__file__).parent.parent.parent / "UI"
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

def main():
    """组件布局页面主函数"""
    st.title("🏠 组件布局管理")
    
    # 检查数据管理中心是否已初始化
    if 'data_manager_initialized' not in st.session_state:
        st.error("❌ 数据管理中心未初始化，请先访问主页面")
        return
    
    # 创建布局
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("组件控制")
        component_control_panel()
        
        st.header("组件列表")
        component_list_panel()
    
    with col2:
        st.header("布局可视化")
        layout_visualization_panel()

def component_control_panel():
    """组件控制面板 - 模拟原始UI的绘制模式控制"""
    
    # 绘制模式控制 - 模拟原始UI的按钮组
    st.subheader("🎨 绘制模式")
    
    # 创建按钮组，模拟原始UI的绘制模式选择
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔲 矩形", key="rect_draw_mode", type="primary"):
            st.session_state.current_draw_mode = "rect"
            st.success("矩形绘制模式已激活")
        
        if st.button("⭕ 圆形", key="circle_draw_mode", type="primary"):
            st.session_state.current_draw_mode = "circle"
            st.success("圆形绘制模式已激活")
    
    with col2:
        if st.button("💊 胶囊", key="capsule_draw_mode", type="primary"):
            st.session_state.current_draw_mode = "capsule"
            st.success("胶囊绘制模式已激活")
        
        if st.button("📐 散热器", key="radiator_draw_mode", type="primary"):
            st.session_state.current_draw_mode = "radiator"
            st.success("散热器绘制模式已激活")
    
    # 传感器和选择模式
    col3, col4 = st.columns(2)
    
    with col3:
        if st.button("🎯 传感器", key="sensor_draw_mode", type="primary"):
            st.session_state.current_draw_mode = "sensor"
            st.success("传感器放置模式已激活")
    
    with col4:
        if st.button("👆 选择", key="select_draw_mode", type="primary"):
            st.session_state.current_draw_mode = None
            st.success("选择模式已激活")
    
    st.markdown("---")
    
    # 当前模式显示
    current_mode = st.session_state.get('current_draw_mode', None)
    if current_mode:
        mode_names = {
            "rect": "矩形绘制",
            "circle": "圆形绘制",
            "capsule": "胶囊绘制",
            "radiator": "散热器绘制",
            "sensor": "传感器放置"
        }
        st.info(f"当前模式: {mode_names.get(current_mode, current_mode)}")
    else:
        st.info("当前模式: 选择模式")
    
    st.markdown("---")
    
    # 组件添加面板 - 根据当前模式显示相应的参数输入
    st.subheader("➕ 添加组件")
    
    if current_mode == "rect":
        add_rect_component()
    elif current_mode == "circle":
        add_circle_component()
    elif current_mode == "capsule":
        add_capsule_component()
    elif current_mode == "radiator":
        add_radiator_component()
    elif current_mode == "sensor":
        add_sensor_component()
    else:
        st.info("请先选择绘制模式")

def add_rect_component():
    """添加矩形组件"""
    col1, col2 = st.columns(2)
    
    with col1:
        center_x = st.number_input("中心X坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
        width = st.number_input("宽度 (m)", value=0.02, min_value=0.001, max_value=0.1, step=0.001, format="%.3f")
    
    with col2:
        center_y = st.number_input("中心Y坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
        height = st.number_input("高度 (m)", value=0.02, min_value=0.001, max_value=0.1, step=0.001, format="%.3f")
    
    power = st.number_input("功率 (W/m²)", value=1000.0, min_value=0.0, max_value=20000.0, step=100.0)
    
    if st.button("添加矩形组件", type="primary"):
        add_component_to_data_center({
            'type': 'rect',
            'center': [center_x, center_y],
            'width': width,
            'height': height,
            'power': power
        })

def add_circle_component():
    """添加圆形组件"""
    col1, col2 = st.columns(2)
    
    with col1:
        center_x = st.number_input("中心X坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
        radius = st.number_input("半径 (m)", value=0.01, min_value=0.001, max_value=0.05, step=0.001, format="%.3f")
    
    with col2:
        center_y = st.number_input("中心Y坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
        power = st.number_input("功率 (W/m²)", value=1000.0, min_value=0.0, max_value=20000.0, step=100.0)
    
    if st.button("添加圆形组件", type="primary"):
        add_component_to_data_center({
            'type': 'circle',
            'center': [center_x, center_y],
            'radius': radius,
            'power': power
        })

def add_capsule_component():
    """添加胶囊组件"""
    col1, col2 = st.columns(2)
    
    with col1:
        center_x = st.number_input("中心X坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
        length = st.number_input("长度 (m)", value=0.03, min_value=0.001, max_value=0.1, step=0.001, format="%.3f")
    
    with col2:
        center_y = st.number_input("中心Y坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
        width = st.number_input("宽度 (m)", value=0.015, min_value=0.001, max_value=0.1, step=0.001, format="%.3f")
    
    power = st.number_input("功率 (W/m²)", value=1000.0, min_value=0.0, max_value=20000.0, step=100.0)
    
    if st.button("添加胶囊组件", type="primary"):
        add_component_to_data_center({
            'type': 'capsule',
            'center': [center_x, center_y],
            'length': length,
            'width': width,
            'power': power
        })

def add_radiator_component():
    """添加散热器组件"""
    st.info("散热器必须放置在边界上")
    
    # 边界选择
    boundary = st.selectbox("边界位置", ["left", "right", "top", "bottom"], 
                           format_func=lambda x: {"left": "左边界", "right": "右边界", "top": "上边界", "bottom": "下边界"}[x])
    
    col1, col2 = st.columns(2)
    
    with col1:
        if boundary in ["left", "right"]:
            start_y = st.number_input("起始Y坐标 (m)", value=0.02, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
            end_y = st.number_input("结束Y坐标 (m)", value=0.08, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
        else:  # top or bottom
            start_x = st.number_input("起始X坐标 (m)", value=0.02, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
            end_x = st.number_input("结束X坐标 (m)", value=0.08, min_value=0.0, max_value=0.1, step=0.001, format="%.3f")
    
    with col2:
        cooling_temp = st.number_input("散热温度 (K)", value=273.0, min_value=200.0, max_value=400.0, step=1.0)
    
    if st.button("添加散热器", type="primary"):
        # 计算散热器的起始点和结束点
        if boundary == "left":
            start_point = [0.0, start_y]
            end_point = [0.0, end_y]
        elif boundary == "right":
            start_point = [0.1, start_y]
            end_point = [0.1, end_y]
        elif boundary == "top":
            start_point = [start_x, 0.0]
            end_point = [end_x, 0.0]
        else:  # bottom
            start_point = [start_x, 0.1]
            end_point = [end_x, 0.1]
        
        # 计算中心点和长度
        center_x = (start_point[0] + end_point[0]) / 2
        center_y = (start_point[1] + end_point[1]) / 2
        length = ((end_point[0] - start_point[0])**2 + (end_point[1] - start_point[1])**2)**0.5
        
        add_component_to_data_center({
            'type': 'radiator',
            'center': [center_x, center_y],
            'start_point': start_point,
            'end_point': end_point,
            'length': length,
            'cooling_temperature': cooling_temp
        })

def add_sensor_component():
    """添加传感器组件"""
    st.info("传感器用于温度场重构，可设置位置和温度值")
    
    col1, col2 = st.columns(2)
    
    with col1:
        center_x = st.number_input("X坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f", key="sensor_x")
        center_y = st.number_input("Y坐标 (m)", value=0.05, min_value=0.0, max_value=0.1, step=0.001, format="%.3f", key="sensor_y")
    
    with col2:
        temperature = st.number_input("测量温度 (K)", value=298.0, min_value=200.0, max_value=400.0, step=0.1, key="sensor_temp")
        size = st.number_input("显示尺寸 (m)", value=0.003, min_value=0.001, max_value=0.01, step=0.001, format="%.3f", key="sensor_size")
    
    if st.button("添加传感器", type="primary"):
        add_component_to_data_center({
            'type': 'sensor',
            'center': [center_x, center_y],
            'temperature': temperature,
            'size': size
        })

def add_component_to_data_center(component_data):
    """将组件添加到数据中心（物理数据层）"""
    try:
        # 通过数据同步器添加组件
        data_sync = st.session_state.data_synchronizer
        component_id = data_sync.handle_manual_draw(component_data)
        
        st.success(f"✅ 成功添加组件 ID: {component_id}")
        st.rerun()  # 刷新页面以显示新组件
        
    except Exception as e:
        st.error(f"❌ 添加组件失败: {str(e)}")

def component_list_panel():
    """组件列表面板 - 显示和编辑现有组件"""
    try:
        # 从数据中心获取所有组件（物理数据）
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        if not components:
            st.info("暂无组件，请添加组件")
            return
        
        st.write(f"共 {len(components)} 个组件")
        
        # 组件选择
        component_options = []
        for i, comp in enumerate(components):
            comp_type = comp.get('type', 'unknown')
            comp_id = comp.get('id', f'comp_{i}')
            type_icon = {"rect": "🔲", "circle": "⭕", "capsule": "💊", "radiator": "📐"}.get(comp_type, "📦")
            component_options.append(f"{type_icon} {comp_type}_{comp_id}")
        
        selected_idx = st.selectbox("选择组件", range(len(components)), 
                                   format_func=lambda i: component_options[i])
        
        if selected_idx is not None:
            selected_component = components[selected_idx]
            display_component_editor(selected_component, selected_idx)
            
    except Exception as e:
        st.error(f"❌ 获取组件列表失败: {str(e)}")

def display_component_editor(component, index):
    """显示组件编辑器"""
    with st.expander("✏️ 编辑组件属性", expanded=True):
        comp_type = component.get('type', 'unknown')
        
        # 显示基本信息
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**类型:** {comp_type}")
            st.write(f"**ID:** {component.get('id', 'N/A')}")
        with col2:
            center = component.get('center', [0, 0])
            st.write(f"**中心:** ({center[0]:.3f}, {center[1]:.3f})m")
        
        # 根据组件类型显示可编辑属性
        updated_data = {}
        
        if comp_type == 'rect':
            updated_data['width'] = st.number_input("宽度 (m)", value=component.get('width', 0.02), 
                                                   min_value=0.001, max_value=0.1, step=0.001, format="%.3f", key=f"width_{index}")
            updated_data['height'] = st.number_input("高度 (m)", value=component.get('height', 0.02), 
                                                    min_value=0.001, max_value=0.1, step=0.001, format="%.3f", key=f"height_{index}")
            updated_data['power'] = st.number_input("功率 (W/m²)", value=component.get('power', 1000.0), 
                                                   min_value=0.0, max_value=20000.0, step=100.0, key=f"power_{index}")
        
        elif comp_type == 'circle':
            updated_data['radius'] = st.number_input("半径 (m)", value=component.get('radius', 0.01), 
                                                    min_value=0.001, max_value=0.05, step=0.001, format="%.3f", key=f"radius_{index}")
            updated_data['power'] = st.number_input("功率 (W/m²)", value=component.get('power', 1000.0), 
                                                   min_value=0.0, max_value=20000.0, step=100.0, key=f"power_{index}")
        
        elif comp_type == 'capsule':
            updated_data['length'] = st.number_input("长度 (m)", value=component.get('length', 0.03), 
                                                    min_value=0.001, max_value=0.1, step=0.001, format="%.3f", key=f"length_{index}")
            updated_data['width'] = st.number_input("宽度 (m)", value=component.get('width', 0.015), 
                                                   min_value=0.001, max_value=0.1, step=0.001, format="%.3f", key=f"width_{index}")
            updated_data['power'] = st.number_input("功率 (W/m²)", value=component.get('power', 1000.0), 
                                                   min_value=0.0, max_value=20000.0, step=100.0, key=f"power_{index}")
        
        elif comp_type == 'radiator':
            updated_data['cooling_temperature'] = st.number_input("散热温度 (K)", value=component.get('cooling_temperature', 273.0), 
                                                                 min_value=200.0, max_value=400.0, step=1.0, key=f"cooling_temp_{index}")
        
        elif comp_type == 'sensor':
            updated_data['temperature'] = st.number_input("测量温度 (K)", value=component.get('temperature', 298.0), 
                                                         min_value=200.0, max_value=400.0, step=0.1, key=f"sensor_temp_{index}")
            updated_data['size'] = st.number_input("显示尺寸 (m)", value=component.get('size', 0.003), 
                                                  min_value=0.001, max_value=0.01, step=0.001, format="%.3f", key=f"sensor_size_{index}")
        
        # 更新和删除按钮
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 更新组件", key=f"update_{index}"):
                update_component(component.get('id'), updated_data)
        
        with col2:
            if st.button("🗑️ 删除组件", key=f"delete_{index}"):
                delete_component(component.get('id'))

def update_component(component_id, updated_data):
    """更新组件数据"""
    try:
        data_sync = st.session_state.data_synchronizer
        data_sync.handle_component_update(component_id, updated_data)
        st.success("✅ 组件更新成功")
        st.rerun()
    except Exception as e:
        st.error(f"❌ 更新组件失败: {str(e)}")

def delete_component(component_id):
    """删除组件"""
    try:
        data_sync = st.session_state.data_synchronizer
        data_sync.handle_component_delete(component_id)
        st.success("✅ 组件删除成功")
        st.rerun()
    except Exception as e:
        st.error(f"❌ 删除组件失败: {str(e)}")

def layout_visualization_panel():
    """布局可视化面板 - 使用Plotly显示组件布局"""
    try:
        # 获取布局参数
        layout_size = st.session_state.get('layout_size', (0.1, 0.1))
        
        # 创建Plotly图形
        fig = create_layout_plot(layout_size)
        
        # 显示图形
        st.plotly_chart(fig, width='stretch', key="layout_plot")
        
    except Exception as e:
        st.error(f"❌ 可视化显示失败: {str(e)}")

def create_layout_plot(layout_size):
    """创建布局可视化图形"""
    fig = go.Figure()
    
    # 设置布局边界
    fig.add_shape(
        type="rect",
        x0=0, y0=0, x1=layout_size[0], y1=layout_size[1],
        line=dict(color="black", width=2),
        fillcolor="rgba(0,0,0,0)"
    )
    
    try:
        # 获取所有组件（物理数据）
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        # 绘制每个组件
        for comp in components:
            add_component_to_plot(fig, comp)
            
    except Exception as e:
        st.warning(f"获取组件数据失败: {str(e)}")
    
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
    
    return fig

def add_component_to_plot(fig, component):
    """将组件添加到Plotly图形中"""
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
            fillcolor=f"rgba{px.colors.hex_to_rgb(color) + (0.3,)}",
            name=f"矩形_{comp_id}"
        )
        
        # 添加功率标签
        power = component.get('power', 0)
        fig.add_annotation(
            x=center[0], y=center[1],
            text=f"{power:.0f}W/m²",
            showarrow=False,
            font=dict(size=10)
        )
    
    elif comp_type == 'circle':
        radius = component.get('radius', 0.01)
        
        # 使用scatter绘制圆形（近似）
        theta = np.linspace(0, 2*np.pi, 50)
        x_circle = center[0] + radius * np.cos(theta)
        y_circle = center[1] + radius * np.sin(theta)
        
        fig.add_trace(go.Scatter(
            x=x_circle, y=y_circle,
            fill="toself",
            fillcolor=f"rgba{px.colors.hex_to_rgb(color) + (0.3,)}",
            line=dict(color=color, width=2),
            name=f"圆形_{comp_id}",
            hoverinfo="name"
        ))
        
        # 添加功率标签
        power = component.get('power', 0)
        fig.add_annotation(
            x=center[0], y=center[1],
            text=f"{power:.0f}W/m²",
            showarrow=False,
            font=dict(size=10)
        )
    
    elif comp_type == 'capsule':
        length = component.get('length', 0.03)
        width = component.get('width', 0.015)
        
        # 简化为椭圆形
        fig.add_shape(
            type="circle",
            x0=center[0] - length/2, y0=center[1] - width/2,
            x1=center[0] + length/2, y1=center[1] + width/2,
            line=dict(color=color, width=2),
            fillcolor=f"rgba{px.colors.hex_to_rgb(color) + (0.3,)}",
        )
        
        # 添加功率标签
        power = component.get('power', 0)
        fig.add_annotation(
            x=center[0], y=center[1],
            text=f"{power:.0f}W/m²",
            showarrow=False,
            font=dict(size=10)
        )
    
    elif comp_type == 'radiator':
        start_point = component.get('start_point', [0, 0])
        end_point = component.get('end_point', [0.1, 0])
        
        fig.add_trace(go.Scatter(
            x=[start_point[0], end_point[0]],
            y=[start_point[1], end_point[1]],
            mode='lines',
            line=dict(color=color, width=8),
            name=f"散热器_{comp_id}",
            hoverinfo="name"
        ))
        
        # 添加温度标签
        cooling_temp = component.get('cooling_temperature', 273.0)
        fig.add_annotation(
            x=center[0], y=center[1],
            text=f"{cooling_temp:.0f}K",
            showarrow=False,
            font=dict(size=10)
        )
    
    elif comp_type == 'sensor':
        size = component.get('size', 0.003)
        
        # 使用圆形标记表示传感器
        fig.add_trace(go.Scatter(
            x=[center[0]],
            y=[center[1]],
            mode='markers',
            marker=dict(
                size=size * 10000,  # 缩放以适应显示
                color=color,
                symbol='star',
                line=dict(color='black', width=1)
            ),
            name=f"传感器_{comp_id}",
            hoverinfo="text",
            hovertext=f"传感器 {comp_id}<br>温度: {component.get('temperature', 0):.1f}K"
        ))
        
        # 添加温度标签
        temperature = component.get('temperature', 0)
        fig.add_annotation(
            x=center[0], y=center[1] - size * 1.5,
            text=f"{temperature:.1f}K",
            showarrow=False,
            font=dict(size=9, color=color)
        )

if __name__ == "__main__":
    main()
