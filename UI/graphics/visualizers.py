"""
可视化器 - 统一的物理场可视化
"""

from typing import Optional, Dict, Any
import numpy as np
from PyQt6.QtGui import QPixmap

from graphics.renderers import GraphicsRenderer
from graphics.styles import GraphicsStyle, StylePresets


class FieldVisualizer:
    """物理场可视化器"""
    
    @staticmethod
    def visualize_field(data: np.ndarray,
                       scene_width: float,
                       scene_height: float,
                       field_type: str = "general",
                       style_override: Optional[GraphicsStyle] = None,
                       metadata: Optional[Dict[str, Any]] = None) -> QPixmap:
        """
        可视化物理场数据
        
        Args:
            data: 物理场数据
            scene_width: 场景宽度
            scene_height: 场景高度
            field_type: 场类型 ('thermal', 'sdf', 'general')
            style_override: 样式覆盖
            metadata: 元数据
        """
        # 选择样式
        if style_override:
            style = style_override
        else:
            style = FieldVisualizer._get_default_style(field_type)
        
        # 如果有元数据，更新样式
        if metadata and "unit" in metadata:
            if not style.colorbar_label or style.colorbar_label == "Value":
                style.colorbar_label = f"值 ({metadata['unit']})"
        
        return GraphicsRenderer.render_field(data, scene_width, scene_height, style)
    
    @staticmethod
    def _get_default_style(field_type: str) -> GraphicsStyle:
        """根据场类型获取默认样式"""
        if field_type == "thermal" or field_type == "temperature":
            return StylePresets.thermal()
        elif field_type == "sdf":
            return StylePresets.sdf()
        else:
            return StylePresets.minimal()


class ThermalVisualizer:
    """温度场专用可视化器"""
    
    @staticmethod
    def create_temperature_field(temperature_data: np.ndarray,
                               scene_width: float,
                               scene_height: float,
                               show_colorbar: bool = True) -> QPixmap:
        """创建温度场可视化"""
        style = StylePresets.thermal()
        style.show_colorbar = show_colorbar
        
        return GraphicsRenderer.render_field(
            temperature_data, scene_width, scene_height, style
        )
    
    @staticmethod 
    def create_temperature_gradient(temperature_data: np.ndarray,
                                  scene_width: float,
                                  scene_height: float) -> QPixmap:
        """创建温度梯度可视化"""
        # 计算梯度
        gradient_y, gradient_x = np.gradient(temperature_data)
        gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
        
        # 使用特殊样式
        style = StylePresets.thermal()
        style.colormap = "hot"
        style.colorbar_label = "温度梯度 (K/m)"
        
        return GraphicsRenderer.render_field(
            gradient_magnitude, scene_width, scene_height, style
        )
