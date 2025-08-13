"""
图像管理器 - 统一的图像缓存和显示管理
"""

from typing import Dict, Optional, Any, Callable
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QGraphicsScene, QGraphicsPixmapItem
import numpy as np

from graphics.visualizers import FieldVisualizer, ThermalVisualizer
from graphics.renderers import GraphicsRenderer


class GraphicsManager(QObject):
    """图像管理器 - 简化版本"""
    
    # 信号
    image_computed = pyqtSignal(str)  # image_type
    image_displayed = pyqtSignal(str)  # image_type
    display_cleared = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.image_cache: Dict[str, QPixmap] = {}
        self.current_display: Optional[str] = None
        self.scene: Optional[QGraphicsScene] = None
        self.current_background_item: Optional[QGraphicsPixmapItem] = None
        
        # 支持的图像类型
        self.supported_types = {
            'sdf': 'SDF场',
            'temperature': '温度场',
            'thermal': '温度场',
            'voronoi': '泰森多边形'
        }
    
    def set_scene(self, scene: QGraphicsScene):
        """设置Qt场景"""
        self.scene = scene
    
    def create_field_image(self, image_type: str, data: np.ndarray, 
                          scene_width: float, scene_height: float,
                          metadata: Optional[Dict] = None) -> bool:
        """创建并缓存物理场图像"""
        try:
            pixmap = FieldVisualizer.visualize_field(
                data, scene_width, scene_height, 
                field_type=image_type, metadata=metadata
            )
            
            self.image_cache[image_type] = pixmap
            self.image_computed.emit(image_type)
            print(f"[GraphicsManager] {image_type} 图像创建完成")
            return True
        except Exception as e:
            print(f"[GraphicsManager] 创建 {image_type} 失败: {e}")
            return False
    
    def create_thermal_image(self, data: np.ndarray,
                           scene_width: float, scene_height: float,
                           show_gradient: bool = False) -> bool:
        """创建温度场图像"""
        try:
            if show_gradient:
                pixmap = ThermalVisualizer.create_temperature_gradient(
                    data, scene_width, scene_height
                )
                image_type = 'thermal_gradient'
            else:
                pixmap = ThermalVisualizer.create_temperature_field(
                    data, scene_width, scene_height
                )
                image_type = 'thermal'
            
            self.image_cache[image_type] = pixmap
            self.image_computed.emit(image_type)
            print(f"[GraphicsManager] {image_type} 图像创建完成")
            return True
        except Exception as e:
            print(f"[GraphicsManager] 创建热场图像失败: {e}")
            return False
    
    def display_image(self, image_type: str) -> bool:
        """显示缓存的图像"""
        if image_type not in self.image_cache:
            print(f"[GraphicsManager] 图像 {image_type} 未缓存")
            return False
        
        if not self.scene:
            print(f"[GraphicsManager] 场景未设置")
            return False
        
        try:
            # 清除当前显示
            self._clear_display()
            
            # 显示新图像
            pixmap = self.image_cache[image_type]
            self.current_background_item = GraphicsRenderer.add_to_scene(
                self.scene, pixmap, position=(0, 0), z_value=-10,
                replace_existing=self.current_background_item
            )
            
            self.current_display = image_type
            self.image_displayed.emit(image_type)
            print(f"[GraphicsManager] 显示 {image_type}")
            return True
        except Exception as e:
            print(f"[GraphicsManager] 显示失败: {e}")
            return False
    
    def clear_display(self):
        """清除显示"""
        self._clear_display()
        self.current_display = None
        self.display_cleared.emit()
    
    def _clear_display(self):
        """内部清除方法"""
        if self.current_background_item and self.scene:
            try:
                if self.current_background_item.scene():
                    self.scene.removeItem(self.current_background_item)
                self.current_background_item = None
            except RuntimeError:
                self.current_background_item = None
    
    def get_cached_images(self) -> list:
        """获取已缓存的图像类型"""
        return list(self.image_cache.keys())
    
    def is_cached(self, image_type: str) -> bool:
        """检查是否已缓存"""
        return image_type in self.image_cache
    
    def clear_cache(self, image_type: str = None):
        """清除缓存"""
        if image_type is None:
            self.image_cache.clear()
            print("[GraphicsManager] 清除所有缓存")
        elif image_type in self.image_cache:
            del self.image_cache[image_type]
            print(f"[GraphicsManager] 清除 {image_type} 缓存")


# 全局单例
_graphics_manager = None

def get_graphics_manager() -> GraphicsManager:
    """获取图像管理器单例"""
    global _graphics_manager
    if _graphics_manager is None:
        _graphics_manager = GraphicsManager()
    return _graphics_manager
