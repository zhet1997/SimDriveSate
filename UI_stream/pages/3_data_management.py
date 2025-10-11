"""
数据管理页面 - Streamlit版本
负责JSON文件的加载、保存和组件数据的批量管理
完全基于原有的三层数据架构
"""

import streamlit as st
import pandas as pd
import json
import io
import sys
import os
from pathlib import Path

# 添加UI目录到Python路径
ui_dir = Path(__file__).parent.parent.parent / "UI"
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

def main():
    """数据管理页面主函数"""
    st.title("📁 数据管理")
    
    # 检查数据管理中心是否已初始化
    if 'data_manager_initialized' not in st.session_state:
        st.error("❌ 数据管理中心未初始化，请先访问主页面")
        return
    
    # 创建标签页
    tab1, tab2, tab3 = st.tabs([
        "📤 文件操作", 
        "📋 数据编辑", 
        "🔍 数据验证"
    ])
    
    with tab1:
        file_operations_panel()
    
    with tab2:
        data_editing_panel()
    
    with tab3:
        data_validation_panel()

def file_operations_panel():
    """文件操作面板 - JSON文件加载和保存"""
    st.header("📤 JSON文件操作")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📥 加载JSON文件")
        
        # 文件上传
        uploaded_file = st.file_uploader(
            "选择JSON组件文件",
            type=['json'],
            help="上传包含组件数据的JSON文件"
        )
        
        if uploaded_file is not None:
            try:
                # 读取JSON文件内容
                file_content = uploaded_file.read()
                json_data = json.loads(file_content.decode('utf-8'))
                
                # 显示文件信息
                st.success(f"✅ 文件读取成功: {uploaded_file.name}")
                
                # 预览JSON数据
                with st.expander("预览JSON数据"):
                    st.json(json_data)
                
                # 加载按钮
                if st.button("🔄 加载到系统", type="primary"):
                    load_json_to_system(json_data)
                    
            except json.JSONDecodeError as e:
                st.error(f"❌ JSON格式错误: {str(e)}")
            except Exception as e:
                st.error(f"❌ 文件读取失败: {str(e)}")
        
        # 示例文件下载
        st.subheader("📄 示例文件")
        example_data = create_example_json()
        example_json = json.dumps(example_data, indent=2, ensure_ascii=False)
        
        st.download_button(
            label="📥 下载示例JSON文件",
            data=example_json,
            file_name="example_components.json",
            mime="application/json"
        )
    
    with col2:
        st.subheader("📤 保存JSON文件")
        
        try:
            # 获取当前组件数据
            data_sync = st.session_state.data_synchronizer
            components = data_sync.get_all_components()
            
            if components:
                st.info(f"当前系统中有 {len(components)} 个组件")
                
                # 显示组件摘要
                component_summary = get_component_summary(components)
                st.write("**组件摘要:**")
                for comp_type, count in component_summary.items():
                    st.write(f"- {comp_type}: {count}个")
                
                # 转换为JSON格式
                json_components = data_sync.get_components_for_json_export()
                json_data = json.dumps(json_components, indent=2, ensure_ascii=False)
                
                # 预览数据
                with st.expander("预览导出数据"):
                    st.json(json_components)
                
                # 下载按钮
                st.download_button(
                    label="💾 下载JSON文件",
                    data=json_data,
                    file_name="satellite_components.json",
                    mime="application/json",
                    type="primary"
                )
                
            else:
                st.warning("⚠️ 系统中暂无组件数据")
                
        except Exception as e:
            st.error(f"❌ 获取组件数据失败: {str(e)}")

def data_editing_panel():
    """数据编辑面板 - 批量编辑组件数据"""
    st.header("📋 批量数据编辑")
    
    try:
        # 获取组件数据
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        if not components:
            st.warning("⚠️ 暂无组件数据")
            return
        
        # 转换为DataFrame格式
        df_data = []
        for comp in components:
            row = {
                'ID': comp.get('id', ''),
                '类型': comp.get('type', ''),
                '中心X (m)': comp.get('center', [0, 0])[0],
                '中心Y (m)': comp.get('center', [0, 0])[1],
            }
            
            # 根据组件类型添加特定属性
            comp_type = comp.get('type', '')
            if comp_type == 'rect':
                row['宽度 (m)'] = comp.get('width', 0)
                row['高度 (m)'] = comp.get('height', 0)
                row['功率 (W/m²)'] = comp.get('power', 0)
            elif comp_type == 'circle':
                row['半径 (m)'] = comp.get('radius', 0)
                row['功率 (W/m²)'] = comp.get('power', 0)
            elif comp_type == 'capsule':
                row['长度 (m)'] = comp.get('length', 0)
                row['宽度 (m)'] = comp.get('width', 0)
                row['功率 (W/m²)'] = comp.get('power', 0)
            elif comp_type == 'radiator':
                row['长度 (m)'] = comp.get('length', 0)
                row['散热温度 (K)'] = comp.get('cooling_temperature', 273.0)
            
            df_data.append(row)
        
        # 创建DataFrame
        df = pd.DataFrame(df_data)
        
        # 数据编辑器
        st.subheader("组件数据表格")
        edited_df = st.data_editor(
            df,
            width='stretch',
            num_rows="fixed",
            disabled=["ID", "类型"],  # 禁止编辑ID和类型
            key="component_editor"
        )
        
        # 应用更改按钮
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 应用更改", type="primary"):
                apply_batch_changes(components, edited_df)
        
        with col2:
            if st.button("🔄 重置更改"):
                st.rerun()
        
        # 显示更改摘要
        if not df.equals(edited_df):
            st.subheader("更改摘要")
            changes = detect_changes(df, edited_df)
            if changes:
                for change in changes:
                    st.write(f"- {change}")
            else:
                st.info("未检测到更改")
                
    except Exception as e:
        st.error(f"❌ 数据编辑失败: {str(e)}")

def data_validation_panel():
    """数据验证面板"""
    st.header("🔍 数据验证与诊断")
    
    try:
        # 获取组件数据
        data_sync = st.session_state.data_synchronizer
        components = data_sync.get_all_components()
        
        if not components:
            st.warning("⚠️ 暂无组件数据")
            return
        
        # 数据统计
        st.subheader("📊 数据统计")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("总组件数", len(components))
        
        with col2:
            component_types = [comp.get('type', 'unknown') for comp in components]
            st.metric("组件类型数", len(set(component_types)))
        
        with col3:
            power_components = [comp for comp in components if 'power' in comp]
            total_power = sum(comp.get('power', 0) for comp in power_components)
            st.metric("总功率", f"{total_power:.0f} W/m²")
        
        with col4:
            layout_size = st.session_state.get('layout_size', (0.1, 0.1))
            layout_area = layout_size[0] * layout_size[1]
            st.metric("布局域面积", f"{layout_area:.6f} m²")
        
        # 数据验证
        st.subheader("✅ 数据验证")
        validation_results = validate_component_data(components)
        
        if validation_results['valid']:
            st.success("✅ 所有组件数据验证通过")
        else:
            st.error("❌ 发现数据问题:")
            for error in validation_results['errors']:
                st.error(f"- {error}")
        
        # 组件分布分析
        st.subheader("📈 组件分布分析")
        analyze_component_distribution(components)
        
        # 数据完整性检查
        st.subheader("🔧 数据完整性检查")
        integrity_check = check_data_integrity(components)
        
        for check_name, result in integrity_check.items():
            if result['status']:
                st.success(f"✅ {check_name}: {result['message']}")
            else:
                st.warning(f"⚠️ {check_name}: {result['message']}")
                
    except Exception as e:
        st.error(f"❌ 数据验证失败: {str(e)}")

def load_json_to_system(json_data):
    """将JSON数据加载到系统中"""
    try:
        # 导入JSON处理器
        from data_bridge import load_components_from_json_data
        
        # 清空当前数据
        component_manager = st.session_state.component_manager
        component_manager.clear_all_components()
        
        # 加载新数据
        if isinstance(json_data, list):
            # 直接是组件列表
            physical_components = json_data
        else:
            # 可能包含其他元数据
            physical_components = json_data.get('components', json_data)
        
        # 加载到组件管理器
        component_manager.load_components(physical_components)
        
        st.success(f"✅ 成功加载 {len(physical_components)} 个组件")
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ 加载失败: {str(e)}")

def create_example_json():
    """创建示例JSON数据"""
    return [
        {
            "type": "rect",
            "center": [0.03, 0.03],
            "width": 0.02,
            "height": 0.015,
            "power": 1500.0
        },
        {
            "type": "circle", 
            "center": [0.07, 0.03],
            "radius": 0.008,
            "power": 1200.0
        },
        {
            "type": "capsule",
            "center": [0.05, 0.07],
            "length": 0.025,
            "width": 0.012,
            "power": 1800.0
        },
        {
            "type": "radiator",
            "center": [0.05, 0.0],
            "start_point": [0.02, 0.0],
            "end_point": [0.08, 0.0],
            "length": 0.06,
            "cooling_temperature": 273.0
        }
    ]

def get_component_summary(components):
    """获取组件摘要统计"""
    summary = {}
    for comp in components:
        comp_type = comp.get('type', 'unknown')
        summary[comp_type] = summary.get(comp_type, 0) + 1
    return summary

def apply_batch_changes(original_components, edited_df):
    """应用批量更改"""
    try:
        data_sync = st.session_state.data_synchronizer
        
        # 遍历编辑后的数据
        for index, row in edited_df.iterrows():
            component_id = row['ID']
            original_comp = None
            
            # 找到对应的原始组件
            for comp in original_components:
                if str(comp.get('id', '')) == str(component_id):
                    original_comp = comp
                    break
            
            if original_comp is None:
                continue
            
            # 构建更新数据
            updates = {}
            comp_type = original_comp.get('type', '')
            
            # 检查中心坐标更改
            new_center = [row['中心X (m)'], row['中心Y (m)']]
            if new_center != original_comp.get('center', [0, 0]):
                updates['center'] = new_center
            
            # 检查类型特定属性更改
            if comp_type in ['rect', 'capsule']:
                if '宽度 (m)' in row and row['宽度 (m)'] != original_comp.get('width', 0):
                    updates['width'] = row['宽度 (m)']
                if '高度 (m)' in row and row['高度 (m)'] != original_comp.get('height', 0):
                    updates['height'] = row['高度 (m)']
            
            if comp_type == 'circle':
                if '半径 (m)' in row and row['半径 (m)'] != original_comp.get('radius', 0):
                    updates['radius'] = row['半径 (m)']
            
            if comp_type == 'capsule':
                if '长度 (m)' in row and row['长度 (m)'] != original_comp.get('length', 0):
                    updates['length'] = row['长度 (m)']
            
            if comp_type in ['rect', 'circle', 'capsule']:
                if '功率 (W/m²)' in row and row['功率 (W/m²)'] != original_comp.get('power', 0):
                    updates['power'] = row['功率 (W/m²)']
            
            if comp_type == 'radiator':
                if '散热温度 (K)' in row and row['散热温度 (K)'] != original_comp.get('cooling_temperature', 273.0):
                    updates['cooling_temperature'] = row['散热温度 (K)']
            
            # 应用更新
            if updates:
                data_sync.handle_component_update(component_id, updates)
        
        st.success("✅ 批量更改已应用")
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ 应用更改失败: {str(e)}")

def detect_changes(original_df, edited_df):
    """检测数据更改"""
    changes = []
    
    for index in original_df.index:
        for column in original_df.columns:
            if column in ['ID', '类型']:  # 跳过不可编辑列
                continue
                
            original_value = original_df.loc[index, column]
            edited_value = edited_df.loc[index, column]
            
            if original_value != edited_value:
                component_id = original_df.loc[index, 'ID']
                changes.append(f"组件 {component_id} 的 {column} 从 {original_value} 更改为 {edited_value}")
    
    return changes

def validate_component_data(components):
    """验证组件数据"""
    validation_result = {
        'valid': True,
        'errors': []
    }
    
    layout_size = st.session_state.get('layout_size', (0.1, 0.1))
    
    for i, comp in enumerate(components):
        comp_id = comp.get('id', f'comp_{i}')
        comp_type = comp.get('type', 'unknown')
        center = comp.get('center', [0, 0])
        
        # 检查基本字段
        if not comp_type:
            validation_result['errors'].append(f"组件 {comp_id}: 缺少类型字段")
            validation_result['valid'] = False
        
        if not center or len(center) != 2:
            validation_result['errors'].append(f"组件 {comp_id}: 中心坐标格式错误")
            validation_result['valid'] = False
            continue
        
        # 检查坐标范围
        if center[0] < 0 or center[0] > layout_size[0]:
            validation_result['errors'].append(f"组件 {comp_id}: X坐标超出布局域范围")
            validation_result['valid'] = False
        
        if center[1] < 0 or center[1] > layout_size[1]:
            validation_result['errors'].append(f"组件 {comp_id}: Y坐标超出布局域范围")
            validation_result['valid'] = False
        
        # 检查类型特定字段
        if comp_type == 'rect':
            width = comp.get('width', 0)
            height = comp.get('height', 0)
            if width <= 0 or height <= 0:
                validation_result['errors'].append(f"组件 {comp_id}: 矩形尺寸必须大于0")
                validation_result['valid'] = False
        
        elif comp_type == 'circle':
            radius = comp.get('radius', 0)
            if radius <= 0:
                validation_result['errors'].append(f"组件 {comp_id}: 圆形半径必须大于0")
                validation_result['valid'] = False
        
        # 检查功率值
        if comp_type in ['rect', 'circle', 'capsule']:
            power = comp.get('power', 0)
            if power < 0:
                validation_result['errors'].append(f"组件 {comp_id}: 功率不能为负数")
                validation_result['valid'] = False
    
    return validation_result

def analyze_component_distribution(components):
    """分析组件分布"""
    if not components:
        return
    
    # 组件类型分布
    type_counts = {}
    centers_x = []
    centers_y = []
    
    for comp in components:
        comp_type = comp.get('type', 'unknown')
        type_counts[comp_type] = type_counts.get(comp_type, 0) + 1
        
        center = comp.get('center', [0, 0])
        centers_x.append(center[0])
        centers_y.append(center[1])
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 类型分布饼图
        if type_counts:
            st.write("**组件类型分布**")
            type_df = pd.DataFrame(list(type_counts.items()), columns=['类型', '数量'])
            st.bar_chart(type_df.set_index('类型'))
    
    with col2:
        # 空间分布统计
        st.write("**空间分布统计**")
        if centers_x and centers_y:
            st.write(f"X坐标范围: {min(centers_x):.3f} - {max(centers_x):.3f} m")
            st.write(f"Y坐标范围: {min(centers_y):.3f} - {max(centers_y):.3f} m")
            st.write(f"X坐标平均: {sum(centers_x)/len(centers_x):.3f} m")
            st.write(f"Y坐标平均: {sum(centers_y)/len(centers_y):.3f} m")

def check_data_integrity(components):
    """检查数据完整性"""
    checks = {}
    
    # 检查ID唯一性
    ids = [comp.get('id') for comp in components if comp.get('id') is not None]
    unique_ids = set(ids)
    checks['ID唯一性'] = {
        'status': len(ids) == len(unique_ids),
        'message': f"共{len(ids)}个ID，{len(unique_ids)}个唯一" if len(ids) == len(unique_ids) else f"发现重复ID: {len(ids) - len(unique_ids)}个"
    }
    
    # 检查必需字段
    required_fields = ['type', 'center']
    missing_fields = []
    for comp in components:
        for field in required_fields:
            if field not in comp:
                missing_fields.append(f"组件{comp.get('id', '未知')}缺少{field}")
    
    checks['必需字段完整性'] = {
        'status': len(missing_fields) == 0,
        'message': "所有必需字段完整" if len(missing_fields) == 0 else f"缺少字段: {len(missing_fields)}个"
    }
    
    # 检查数据类型
    type_errors = []
    for comp in components:
        center = comp.get('center')
        if center and (not isinstance(center, list) or len(center) != 2):
            type_errors.append(f"组件{comp.get('id', '未知')}中心坐标格式错误")
    
    checks['数据类型正确性'] = {
        'status': len(type_errors) == 0,
        'message': "所有数据类型正确" if len(type_errors) == 0 else f"类型错误: {len(type_errors)}个"
    }
    
    return checks

if __name__ == "__main__":
    main()
