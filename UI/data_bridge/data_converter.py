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
    
    def convert_physical_to_ui(self, physical_data: Dict) -> Dict:
        """将物理格式转换为UI显示格式"""
        ui_data = {
            'id': physical_data.get('id'),
            'type': physical_data.get('type'),  # Physical格式严格使用type字段
            'power': physical_data.get('power', 0.0)
        }
        
        # 处理坐标：物理格式使用center字段（米单位），转换为UI格式coords（像素单位）
        if 'center' in physical_data:
            # 物理格式：从米转换为像素
            center = physical_data['center']
            ui_data['coords'] = (center[0] * self.scene_scale, center[1] * self.scene_scale)
        else:
            ui_data['coords'] = (0, 0)
        
        # 处理尺寸：物理格式（米单位）转换为UI格式（像素单位）
        comp_type = ui_data['type']
        
        if comp_type == 'rect':
            width = physical_data.get('width', 0.01) * self.scene_scale
            height = physical_data.get('height', 0.01) * self.scene_scale
            ui_data['size'] = [width, height]
        elif comp_type == 'circle':
            radius = physical_data.get('radius', 0.005) * self.scene_scale
            ui_data['size'] = [radius * 2, radius * 2]  # 直径
            ui_data['radius'] = radius
        elif comp_type == 'capsule':
            length = physical_data.get('length', 0.02) * self.scene_scale
            width = physical_data.get('width', 0.01) * self.scene_scale
            ui_data['size'] = [length, width]
        
        # 散热器特殊处理
        if comp_type == 'radiator':
            # 散热器特殊处理：转换start_point和end_point
            start_point = physical_data.get('start_point', [0, 0])
            end_point = physical_data.get('end_point', [0, 0])
            ui_data['start_point'] = (start_point[0] * self.scene_scale, start_point[1] * self.scene_scale)
            ui_data['end_point'] = (end_point[0] * self.scene_scale, end_point[1] * self.scene_scale)
            ui_data['cooling_temperature'] = physical_data.get('cooling_temperature', 273.0)
        
        return ui_data
    
    def create_item_from_ui_state(self, scene, ui_element_state: Dict):
        """根据UI元件状态创建图形项"""
        try:
            # 创建图形元件
            item = create_component_item(ui_element_state)
            
            # 添加到场景
            scene.addItem(item)
            x, y = ui_element_state['coords']
            item.setPos(x, y)  # UI坐标已经是像素单位
            
            return item
            
        except Exception as e:
            print(f"Failed to create item from UI state: {e}")
            return None
    
    def create_item_from_state(self, scene, element_state: Dict, layout_size: tuple):
        """根据元件状态创建图形项"""
        try:
            # 创建图形元件
            item = create_component_item(element_state)
            
            # 添加到场景
            scene.addItem(item)
            x, y = element_state['coords']
            # 如果坐标是米单位，需要转换为像素单位
            if x <= layout_size[0] and y <= layout_size[1]:  # 检查是否为米单位
                x *= self.scene_scale
                y *= self.scene_scale
            item.setPos(x, y)  # 设置位置
            
            return item
            
        except Exception as e:
            print(f"Failed to create item from state: {e}")
            return None
