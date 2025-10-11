"""
场可视化页面 - Streamlit版本
负责各种物理场的计算和可视化显示
集成原有的backends计算模块
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import sys
import os
from pathlib import Path

# 添加UI目录到Python路径
ui_dir = Path(__file__).parent.parent.parent / "UI"
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

def main():
    """场可视化页面主函数"""
    st.title("📊 场可视化与计算")
    
    # 检查数据管理中心是否已初始化
    if 'data_manager_initialized' not in st.session_state:
        st.error("❌ 数据管理中心未初始化，请先访问主页面")
        return
    
    # 检查是否有组件数据
    try:
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        if not components:
            st.warning("⚠️ 暂无组件数据，请先在组件布局页面添加组件")
            return
            
    except Exception as e:
        st.error(f"❌ 获取组件数据失败: {str(e)}")
        return
    
    # 创建标签页
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔵 SDF场", 
        "🔥 温度场仿真", 
        "🧠 POD温度预测", 
        "🔺 泰森多边形", 
        "🔄 温度场重构"
    ])
    
    with tab1:
        sdf_field_panel()
    
    with tab2:
        thermal_simulation_panel()
    
    with tab3:
        pod_prediction_panel()
    
    with tab4:
        voronoi_panel()
    
    with tab5:
        temperature_reconstruction_panel()

def sdf_field_panel():
    """SDF场计算和显示面板"""
    st.header("🔵 符号距离场 (SDF)")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("计算参数")
        
        # 网格分辨率
        grid_resolution = st.slider("网格分辨率", min_value=32, max_value=256, value=128, step=32)
        
        # 计算按钮
        if st.button("🔄 计算SDF场", type="primary"):
            with st.spinner("正在计算SDF场..."):
                sdf_result = compute_sdf_field(grid_resolution)
                
                if sdf_result is not None:
                    st.session_state['sdf_field'] = sdf_result
                    st.success("✅ SDF场计算完成")
                else:
                    st.error("❌ SDF场计算失败")
        
        # 显示计算信息
        if 'sdf_field' in st.session_state:
            sdf_data = st.session_state.get('sdf_field')
            st.info(f"""
            **计算结果信息:**
            - 网格尺寸: {sdf_data.shape}
            - 数值范围: [{sdf_data.min():.3f}, {sdf_data.max():.3f}]
            - 数据类型: {sdf_data.dtype}
            """)
    
    with col2:
        st.subheader("SDF场可视化")
        
        if 'sdf_field' in st.session_state:
            display_sdf_field(st.session_state.get('sdf_field'))
        else:
            st.info("请先计算SDF场")

def thermal_simulation_panel():
    """温度场仿真面板"""
    st.header("🔥 温度场仿真")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("仿真参数")
        
        # 网格分辨率
        grid_resolution = st.slider("网格分辨率", min_value=64, max_value=512, value=256, step=64, key="thermal_grid")
        
        # 边界温度
        boundary_temp = st.number_input("边界温度 (K)", value=298.0, min_value=200.0, max_value=400.0, step=1.0)
        
        # 计算按钮
        if st.button("🔄 计算温度场", type="primary"):
            with st.spinner("正在进行温度场仿真..."):
                thermal_result = compute_thermal_field(grid_resolution, boundary_temp)
                
                if thermal_result is not None:
                    st.session_state['thermal_field'] = thermal_result
                    st.success("✅ 温度场仿真完成")
                else:
                    st.error("❌ 温度场仿真失败")
        
        # 显示计算信息
        if 'thermal_field' in st.session_state:
            thermal_data = st.session_state.get('thermal_field')
            st.info(f"""
            **仿真结果信息:**
            - 网格尺寸: {thermal_data.shape}
            - 温度范围: [{thermal_data.min():.1f}, {thermal_data.max():.1f}] K
            - 平均温度: {thermal_data.mean():.1f} K
            """)
    
    with col2:
        st.subheader("温度场可视化")
        
        if 'thermal_field' in st.session_state:
            display_thermal_field(st.session_state.get('thermal_field'))
        else:
            st.info("请先计算温度场")

def pod_prediction_panel():
    """POD温度预测面板"""
    st.header("🧠 POD温度预测")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("预测参数")
        
        st.info("POD (Proper Orthogonal Decomposition) 基于机器学习的温度场快速预测")
        
        # 网格分辨率
        grid_resolution = st.slider("网格分辨率", min_value=64, max_value=512, value=256, step=64, key="pod_grid")
        
        # 计算按钮
        if st.button("🔄 POD温度预测", type="primary"):
            with st.spinner("正在进行POD温度预测..."):
                pod_result = compute_pod_temperature_field(grid_resolution)
                
                if pod_result is not None:
                    st.session_state['pod_field'] = pod_result
                    st.success("✅ POD温度预测完成")
                else:
                    st.error("❌ POD温度预测失败")
        
        # 显示预测信息
        if 'pod_field' in st.session_state:
            pod_data = st.session_state.get('pod_field')
            st.info(f"""
            **预测结果信息:**
            - 网格尺寸: {pod_data.shape}
            - 温度范围: [{pod_data.min():.1f}, {pod_data.max():.1f}] K
            - 预测精度: 基于训练数据集
            """)
    
    with col2:
        st.subheader("POD预测结果")
        
        if 'pod_field' in st.session_state:
            display_thermal_field(st.session_state.get('pod_field'), title="POD温度预测")
        else:
            st.info("请先进行POD预测")

def voronoi_panel():
    """泰森多边形面板"""
    st.header("🔺 泰森多边形")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("计算参数")
        
        st.info("基于组件中心点的泰森多边形划分")
        
        # 网格分辨率
        grid_resolution = st.slider("网格分辨率", min_value=64, max_value=256, value=128, step=32, key="voronoi_grid")
        
        # 计算按钮
        if st.button("🔄 计算泰森多边形", type="primary"):
            with st.spinner("正在计算泰森多边形..."):
                voronoi_result = compute_voronoi_field(grid_resolution)
                
                if voronoi_result is not None:
                    st.session_state['voronoi_field'] = voronoi_result
                    st.success("✅ 泰森多边形计算完成")
                else:
                    st.error("❌ 泰森多边形计算失败")
        
        # 显示计算信息
        if 'voronoi_field' in st.session_state:
            voronoi_data = st.session_state.get('voronoi_field')
            st.info(f"""
            **计算结果信息:**
            - 网格尺寸: {voronoi_data.shape}
            - 区域数量: {len(np.unique(voronoi_data))}
            - 数据类型: {voronoi_data.dtype}
            """)
    
    with col2:
        st.subheader("泰森多边形可视化")
        
        if 'voronoi_field' in st.session_state and st.session_state['voronoi_field'] is not None:
            display_voronoi_field(st.session_state.get('voronoi_field'))
        else:
            st.info("请先计算泰森多边形")

def temperature_reconstruction_panel():
    """温度场重构面板"""
    st.header("🔄 温度场重构")
    
    st.info("此功能需要先在组件布局页面添加温度传感器测点")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("重构参数")
        
        # 重构方法
        reconstruction_method = st.selectbox(
            "重构方法",
            ["voronoi", "kriging", "rbf"],
            format_func=lambda x: {
                "voronoi": "泰森多边形插值",
                "kriging": "克里金插值", 
                "rbf": "径向基函数插值"
            }[x]
        )
        
        # 网格分辨率
        grid_resolution = st.slider("网格分辨率", min_value=64, max_value=256, value=128, step=32, key="recon_grid")
        
        # 计算按钮
        if st.button("🔄 执行温度重构", type="primary"):
            result = compute_temperature_reconstruction(reconstruction_method, grid_resolution)
            if result is not None:
                st.session_state.reconstruction_field = result
                st.session_state.field_cache['reconstruction'] = result
                st.rerun()
    
    with col2:
        st.subheader("重构结果")
        
        # 显示传感器信息
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        sensors = [c for c in components if c.get('type') == 'sensor']
        
        st.write(f"**检测到传感器数量:** {len(sensors)}")
        
        if len(sensors) == 0:
            st.warning("⚠️ 尚未添加传感器测点，请先在组件布局页面添加")
        else:
            # 显示传感器列表
            sensor_df = pd.DataFrame([{
                'ID': s.get('id', 'N/A'),
                'X(m)': f"{s.get('center', [0,0])[0]:.3f}",
                'Y(m)': f"{s.get('center', [0,0])[1]:.3f}",
                '温度(K)': f"{s.get('temperature', 0):.1f}"
            } for s in sensors])
            st.dataframe(sensor_df, width='stretch')
            
            # 如果有重构结果，显示
            if 'reconstruction_field' in st.session_state:
                st.success("✅ 温度场重构完成")
                fig = create_field_heatmap(
                    st.session_state.reconstruction_field,
                    "重构温度场",
                    "温度 (K)"
                )
                st.plotly_chart(fig, width='stretch')

def compute_sdf_field(grid_resolution):
    """计算SDF场"""
    try:
        # 导入SDF后端
        from backends.interfaces import SDFBackend
        
        # 获取组件数据
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        # 获取布局参数
        layout_size = st.session_state.get('layout_size', (0.1, 0.1))
        
        # 创建SDF后端实例
        sdf_backend = SDFBackend()
        
        # 计算SDF
        grid_shape = (grid_resolution, grid_resolution)
        sdf_array = sdf_backend.compute(components, grid_shape, layout_size)
        
        return sdf_array
        
    except Exception as e:
        st.error(f"SDF计算失败: {str(e)}")
        return None

def compute_thermal_field(grid_resolution, boundary_temp):
    """计算温度场"""
    try:
        # 导入热仿真后端
        from backends.interfaces import ThermalBackend
        
        # 获取组件数据（JSON格式）
        data_sync = st.session_state.data_synchronizer
        json_components = data_sync.get_components_for_json_export()
        
        # 获取布局参数
        layout_size = st.session_state.get('layout_size', (0.1, 0.1))
        
        # 创建热仿真后端实例
        thermal_backend = ThermalBackend()
        
        # 计算温度场
        grid_shape = (grid_resolution, grid_resolution)
        temp_array = thermal_backend.compute(
            json_components=json_components,
            grid_shape=grid_shape,
            layout_domain=layout_size,
            boundary_temperature=boundary_temp
        )
        
        return temp_array
        
    except Exception as e:
        st.error(f"温度场计算失败: {str(e)}")
        return None

def compute_pod_temperature_field(grid_resolution):
    """计算POD温度预测"""
    try:
        # 导入POD后端
        from backends.pod_temperature_backend import PODTemperatureBackend
        
        # 获取组件数据
        data_sync = st.session_state.data_synchronizer
        json_components = data_sync.get_components_for_json_export()
        
        # 获取布局参数
        layout_size = st.session_state.get('layout_size', (0.1, 0.1))
        
        # 创建POD后端实例
        pod_backend = PODTemperatureBackend()
        
        # 计算POD温度预测
        grid_shape = (grid_resolution, grid_resolution)
        temp_array = pod_backend.compute(
            json_components=json_components,
            grid_shape=grid_shape,
            layout_domain=layout_size
        )
        
        return temp_array
        
    except Exception as e:
        st.error(f"POD温度预测失败: {str(e)}")
        return None

def compute_voronoi_field(grid_resolution):
    """计算泰森多边形"""
    try:
        # 导入Voronoi后端
        from backends.interfaces import VoronoiBackend
        
        # 获取组件数据
        data_sync = st.session_state.data_synchronizer
        json_components = data_sync.get_components_for_json_export()
        
        # 获取布局参数
        layout_size = st.session_state.get('layout_size', (0.1, 0.1))
        
        # 创建Voronoi后端实例
        voronoi_backend = VoronoiBackend()
        
        # 计算泰森多边形
        grid_shape = (grid_resolution, grid_resolution)
        voronoi_array = voronoi_backend.compute(
            json_components=json_components,
            grid_shape=grid_shape,
            layout_domain=layout_size
        )
        
        return voronoi_array
        
    except Exception as e:
        st.error(f"泰森多边形计算失败: {str(e)}")
        return None

def display_sdf_field(sdf_data):
    """显示SDF场"""
    if sdf_data is None:
        st.error("SDF场数据为空")
        return
        
    try:
        # 创建热力图
        fig = go.Figure(data=go.Heatmap(
            z=sdf_data,
            colorscale='RdBu_r',
            colorbar=dict(title="SDF值"),
            hoverongaps=False
        ))
    except Exception as e:
        st.error(f"创建SDF场图表失败: {str(e)}")
        return
    
    fig.update_layout(
        title="符号距离场 (SDF)",
        xaxis_title="X方向网格",
        yaxis_title="Y方向网格",
        width=600,
        height=600
    )
    
    st.plotly_chart(fig, width='stretch')

def compute_temperature_reconstruction(method, grid_resolution):
    """计算温度场重构"""
    try:
        from backends.interfaces import ReconstructionBackend
        
        # 获取传感器数据
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        sensors = [c for c in components if c.get('type') == 'sensor']
        
        if len(sensors) == 0:
            st.error("❌ 没有传感器数据，无法进行温度重构")
            return None
        
        # 获取布局参数
        layout_size = st.session_state.get('layout_size', (0.1, 0.1))
        
        # 准备传感器数据（物理坐标）
        sensor_data = []
        for sensor in sensors:
            center = sensor.get('center', [0, 0])
            temperature = sensor.get('temperature', 298.0)
            
            # 转换为网格坐标
            grid_x = center[0] / layout_size[0] * grid_resolution
            grid_y = center[1] / layout_size[1] * grid_resolution
            
            sensor_data.append({
                'position': (grid_x, grid_y),
                'temperature': temperature
            })
        
        st.info(f"使用{len(sensor_data)}个传感器进行{method}温度场重构...")
        
        # 创建重构后端
        recon_backend = ReconstructionBackend(reconstruction_method=method)
        
        # 执行重构
        grid_shape = (grid_resolution, grid_resolution)
        result = recon_backend.compute(
            sensor_data=sensor_data,
            grid_shape=grid_shape,
            layout_domain=layout_size
        )
        
        st.success(f"✅ 温度场重构完成！使用了{len(sensor_data)}个传感器测点")
        return result
        
    except Exception as e:
        st.error(f"❌ 温度重构计算失败: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return None

def display_thermal_field(temp_data, title="温度场"):
    """显示温度场"""
    if temp_data is None:
        st.error("温度场数据为空")
        return
        
    try:
        # 创建温度热力图
        fig = go.Figure(data=go.Heatmap(
            z=temp_data,
            colorscale='Hot',
            colorbar=dict(title="温度 (K)"),
            hoverongaps=False
        ))
    except Exception as e:
        st.error(f"创建温度场图表失败: {str(e)}")
        return
    
    fig.update_layout(
        title=title,
        xaxis_title="X方向网格",
        yaxis_title="Y方向网格", 
        width=600,
        height=600
    )
    
    st.plotly_chart(fig, width='stretch')
    
    # 显示温度统计信息
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("最低温度", f"{temp_data.min():.1f} K")
    with col2:
        st.metric("最高温度", f"{temp_data.max():.1f} K")
    with col3:
        st.metric("平均温度", f"{temp_data.mean():.1f} K")

def display_voronoi_field(voronoi_data):
    """显示泰森多边形"""
    if voronoi_data is None:
        st.error("泰森多边形数据为空")
        return
        
    try:
        # 创建离散颜色图
        fig = go.Figure(data=go.Heatmap(
            z=voronoi_data,
            colorscale='viridis',
            colorbar=dict(title="区域ID"),
            hoverongaps=False
        ))
    except Exception as e:
        st.error(f"创建泰森多边形图表失败: {str(e)}")
        return
    
    fig.update_layout(
        title="泰森多边形区域划分",
        xaxis_title="X方向网格",
        yaxis_title="Y方向网格",
        width=600,
        height=600
    )
    
    st.plotly_chart(fig, width='stretch')
    
    # 显示区域统计
    unique_regions = np.unique(voronoi_data)
    st.info(f"共划分为 {len(unique_regions)} 个区域")

if __name__ == "__main__":
    main()
