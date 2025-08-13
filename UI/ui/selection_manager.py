"""
选择管理器
负责组件的选择、高亮显示等交互功能
"""

from typing import Optional
from PyQt6.QtWidgets import QGraphicsScene


class SelectionManager:
    """选择管理器 - 处理组件选择和高亮显示"""
    
    def __init__(self, scene: QGraphicsScene):
        self.scene = scene
        self.selected_component_id: Optional[str] = None
    
    def highlight_component_in_scene(self, component_id: str):
        """在场景中高亮指定组件"""
        # 首先清除所有高亮
        self.clear_all_highlights()
        
        # 查找并高亮指定组件
        for item in self.scene.items():
            if hasattr(item, 'get_state') and hasattr(item, 'set_highlighted'):
                state = item.get_state()
                if state.get('id') == component_id:
                    item.set_highlighted(True)
                    self.selected_component_id = component_id
                    print(f"[SelectionManager] 高亮组件: {component_id}")
                    break
    
    def clear_all_highlights(self):
        """清除场景中所有组件的高亮"""
        for item in self.scene.items():
            if hasattr(item, 'set_highlighted'):
                item.set_highlighted(False)
        self.selected_component_id = None
    
    def remove_graphics_item_by_id(self, component_id: str):
        """通过组件ID从场景中移除对应的图像项"""
        try:
            for item in self.scene.items():
                if hasattr(item, 'get_state'):
                    state = item.get_state()
                    if state.get('id') == component_id:
                        print(f"[SelectionManager] 从场景移除组件图像: {component_id}")
                        self.scene.removeItem(item)
                        # 强制刷新场景
                        self.scene.update()
                        for view in self.scene.views():
                            view.update()
                        
                        # 如果移除的是当前选中的组件，清除选择
                        if self.selected_component_id == component_id:
                            self.selected_component_id = None
                        break
        except Exception as e:
            print(f"[SelectionManager] 移除图像项失败: {e}")
    
    def get_selected_component_id(self) -> Optional[str]:
        """获取当前选中的组件ID"""
        return self.selected_component_id
