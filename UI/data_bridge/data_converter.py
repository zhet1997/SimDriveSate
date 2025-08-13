"""
数据转换器
负责不同数据格式之间的转换
"""

from typing import Dict, List
from ui.components import create_component_item


class DataConverter:
    """数据转换器 - 处理不同格式之间的数据转换"""
    
    def __init__(self, scene_scale: float):
        self.scene_scale = scene_scale
    
    def convert_manager_data_to_ui(self, comp_data: Dict) -> Dict:
        """将数据管理器格式转换为UI显示格式"""
        ui_data = {
            'id': comp_data.get('id'),
            'type': comp_data.get('type', comp_data.get('shape')),  # 兼容shape字段
            'power': comp_data.get('power', 0.0)
        }
        
        # 转换坐标（从米到像素）
        center = comp_data.get('center', [0, 0])
        ui_data['coords'] = (center[0] * self.scene_scale, center[1] * self.scene_scale)
        
        # 转换尺寸（根据类型处理）
        comp_type = ui_data['type']
        if comp_type == 'rect':
            width = comp_data.get('width', 0.01) * self.scene_scale
            height = comp_data.get('height', 0.01) * self.scene_scale
            ui_data['size'] = [width, height]
        elif comp_type == 'circle':
            radius = comp_data.get('radius', 0.005) * self.scene_scale
            ui_data['size'] = [radius * 2, radius * 2]  # 直径
            ui_data['radius'] = radius
        elif comp_type == 'capsule':
            length = comp_data.get('length', 0.02) * self.scene_scale
            width = comp_data.get('width', 0.01) * self.scene_scale
            ui_data['size'] = [length, width]
        
        return ui_data
    
    def create_item_from_ui_state(self, scene, ui_component_state: Dict):
        """根据UI组件状态创建图形项"""
        try:
            # 创建图形元件
            item = create_component_item(ui_component_state)
            
            # 添加到场景
            scene.addItem(item)
            x, y = ui_component_state['coords']
            item.setPos(x, y)  # UI坐标已经是像素单位
            
            return item
            
        except Exception as e:
            print(f"Failed to create item from UI state: {e}")
            return None
    
    def create_item_from_state(self, scene, component_state: Dict, layout_size: tuple):
        """根据组件状态创建图形项"""
        try:
            # 创建图形元件
            item = create_component_item(component_state)
            
            # 添加到场景
            scene.addItem(item)
            x, y = component_state['coords']
            # 如果坐标是米单位，需要转换为像素单位
            if x <= layout_size[0] and y <= layout_size[1]:  # 检查是否为米单位
                x *= self.scene_scale
                y *= self.scene_scale
            item.setPos(x, y)  # 设置位置
            
            return item
            
        except Exception as e:
            print(f"Failed to create item from state: {e}")
            return None
