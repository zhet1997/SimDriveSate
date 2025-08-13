"""
图形渲染器 - Qt与Matplotlib集成
"""

import io
from typing import Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import QPointF

from graphics.styles import GraphicsStyle, GraphicsConstants


class GraphicsRenderer:
    """图形渲染器 - 简化的Qt-Matplotlib集成"""
    
    @staticmethod
    def render_field(data: np.ndarray, 
                    scene_width: float, 
                    scene_height: float,
                    style: GraphicsStyle) -> QPixmap:
        """渲染物理场数据为QPixmap"""
        dpi = style.dpi
        fig_width = scene_width / dpi
        fig_height = scene_height / dpi
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)
        fig.patch.set_facecolor('none')
        ax.set_facecolor('none')
        
        # 渲染数据 (origin='upper'匹配Qt坐标系)
        im = ax.imshow(data, 
                      cmap=style.colormap,
                      origin='upper',
                      extent=[0, scene_width, scene_height, 0],
                      alpha=style.alpha)
        
        # 可选色条
        if style.show_colorbar:
            cbar = plt.colorbar(im, ax=ax, fraction=GraphicsConstants.COLORBAR_FRACTION, 
                              pad=0.02, shrink=0.8)
            cbar.set_label(style.colorbar_label, fontsize=10)
            plt.subplots_adjust(left=0, right=0.85, top=1, bottom=0)
        else:
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        
        # 隐藏坐标轴
        ax.axis('off')
        ax.set_xlim(0, scene_width)
        ax.set_ylim(scene_height, 0)
        
        # 转换为QPixmap
        pixmap = GraphicsRenderer._fig_to_pixmap(fig, dpi)
        plt.close(fig)
        
        return pixmap
    
    @staticmethod
    def _fig_to_pixmap(fig, dpi: int) -> QPixmap:
        """将matplotlib figure转换为QPixmap"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, 
                   bbox_inches='tight', pad_inches=0,
                   facecolor='none', edgecolor='none')
        buf.seek(0)
        
        image = QImage()
        image.loadFromData(buf.getvalue())
        return QPixmap.fromImage(image)
    
    @staticmethod
    def add_to_scene(scene: QGraphicsScene, 
                    pixmap: QPixmap,
                    position: Tuple[float, float] = (0, 0),
                    z_value: float = -10,
                    replace_existing: Optional[QGraphicsPixmapItem] = None) -> QGraphicsPixmapItem:
        """将图像添加到Qt场景"""
        # 移除旧图像
        if replace_existing and replace_existing.scene():
            scene.removeItem(replace_existing)
        
        # 添加新图像
        item = scene.addPixmap(pixmap)
        item.setPos(QPointF(*position))
        item.setZValue(z_value)
        
        return item


class CoordinateConverter:
    """坐标转换工具"""
    
    @staticmethod
    def matplotlib_to_qt(matplotlib_y: float, scene_height: float) -> float:
        """Matplotlib坐标转Qt坐标"""
        return scene_height - matplotlib_y
    
    @staticmethod
    def qt_to_matplotlib(qt_y: float, scene_height: float) -> float:
        """Qt坐标转Matplotlib坐标"""
        return scene_height - qt_y
