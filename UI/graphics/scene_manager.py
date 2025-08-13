"""
场景管理器
负责场景设置、网格绘制、比例尺等场景相关功能
"""

import numpy as np
from PyQt6.QtWidgets import QGraphicsScene
from PyQt6.QtGui import QPen, QColor, QFont
from ui.common import GRID_INTERVAL_METERS, Colors


class SceneManager:
    """场景管理器 - 处理场景设置和绘制"""
    
    def __init__(self, scene: QGraphicsScene):
        self.scene = scene
    
    def setup_scene(self, layout_size: tuple, scene_scale: float):
        """设置场景参数"""
        scene_width = layout_size[0] * scene_scale
        scene_height = layout_size[1] * scene_scale
        self.scene.setSceneRect(0, 0, scene_width, scene_height)
        
        # 添加坐标网格
        self.add_grid(layout_size, scene_scale)
    
    def add_grid(self, layout_size: tuple, scene_scale: float):
        """添加坐标网格、比例尺和坐标标签"""
        width, height = layout_size
        scene_width = width * scene_scale
        scene_height = height * scene_scale
        grid_interval = GRID_INTERVAL_METERS * scene_scale
        
        # 绘制垂直线和X轴坐标标签
        pen = QPen(QColor(*Colors.GRID_LINE), 1)
        for i, x in enumerate(np.arange(0, scene_width + grid_interval, grid_interval)):
            self.scene.addLine(x, 0, x, scene_height, pen)
            # 添加X轴坐标标签（毫米单位）
            x_mm = i * GRID_INTERVAL_METERS * 1000
            if i % 2 == 0:  # 只显示偶数标签，避免拥挤
                text_item = self.scene.addText(f"{x_mm:.0f}", QFont("Arial", 7))
                text_item.setPos(x - 8, scene_height + 5)
                text_item.setDefaultTextColor(QColor(*Colors.GRID_LABEL))
            
        # 绘制水平线和Y轴坐标标签
        for i, y in enumerate(np.arange(0, scene_height + grid_interval, grid_interval)):
            self.scene.addLine(0, y, scene_width, y, pen)
            # 添加Y轴坐标标签（毫米单位）
            y_mm = (height * 1000) - (i * GRID_INTERVAL_METERS * 1000)  # Y轴从上到下递减
            if i % 2 == 0:  # 只显示偶数标签，避免拥挤
                text_item = self.scene.addText(f"{y_mm:.0f}", QFont("Arial", 7))
                text_item.setPos(-25, y - 8)
                text_item.setDefaultTextColor(QColor(*Colors.GRID_LABEL))
            
        # 绘制边界
        border_pen = QPen(QColor(*Colors.BORDER_LINE), 2)
        self.scene.addRect(0, 0, scene_width, scene_height, border_pen)
        
        # 添加坐标轴单位标识
        x_unit_label = self.scene.addText("X (mm)", QFont("Arial", 8, QFont.Weight.Bold))
        x_unit_label.setPos(scene_width/2 - 20, scene_height + 20)
        x_unit_label.setDefaultTextColor(QColor(*Colors.GRID_LABEL))
        
        y_unit_label = self.scene.addText("Y (mm)", QFont("Arial", 8, QFont.Weight.Bold))
        y_unit_label.setPos(-55, scene_height/2 - 10)
        y_unit_label.setDefaultTextColor(QColor(*Colors.GRID_LABEL))
        y_unit_label.setRotation(-90)  # 垂直显示
        
        # 添加比例尺
        self.add_scale_ruler(layout_size, scene_scale)
    
    def add_scale_ruler(self, layout_size: tuple, scene_scale: float):
        """添加比例尺"""
        width, height = layout_size
        scene_width = width * scene_scale
        scene_height = height * scene_scale
        
        # 比例尺位置（右下角）
        ruler_x = scene_width - 80
        ruler_y = scene_height - 30
        
        # 比例尺长度（20mm）
        ruler_length_mm = 20
        ruler_length_pixels = (ruler_length_mm / 1000) * scene_scale
        
        # 绘制比例尺线条
        ruler_pen = QPen(QColor(0, 0, 0), 2)
        self.scene.addLine(ruler_x, ruler_y, ruler_x + ruler_length_pixels, ruler_y, ruler_pen)
        
        # 比例尺端点标记
        self.scene.addLine(ruler_x, ruler_y - 3, ruler_x, ruler_y + 3, ruler_pen)
        self.scene.addLine(ruler_x + ruler_length_pixels, ruler_y - 3, 
                          ruler_x + ruler_length_pixels, ruler_y + 3, ruler_pen)
        
        # 比例尺标签
        scale_text = self.scene.addText(f"{ruler_length_mm}mm", QFont("Arial", 9, QFont.Weight.Bold))
        scale_text.setPos(ruler_x + ruler_length_pixels/2 - 15, ruler_y - 20)
        scale_text.setDefaultTextColor(QColor(0, 0, 0))
        
        # 比例尺背景框（提高可读性）
        scale_bg = self.scene.addRect(ruler_x - 5, ruler_y - 25, ruler_length_pixels + 35, 35,
                                     QPen(QColor(200, 200, 200)), QColor(255, 255, 255, 200))
        scale_bg.setZValue(-1)  # 背景在后面
