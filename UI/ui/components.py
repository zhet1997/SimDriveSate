"""
统一图形组件 - 合并所有组件类为统一架构
"""

from typing import Dict
from PyQt6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem, QStyle
from PyQt6.QtGui import QPainter, QColor, QPen, QPainterPath
from PyQt6.QtCore import Qt, QRectF, QPointF
from ui.common import Colors, create_component_font


class ComponentItem(QGraphicsItem):
    """统一组件类 - 支持所有形状类型"""
    
    def __init__(self, element_state: Dict):
        super().__init__()
        self.state = element_state
        self.component_type = element_state.get('type', 'rect')
        
        # 设置基本属性
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        
        # 字体和状态
        self.font = create_component_font()
        self.is_dragging = False
        self.drag_start_pos = None
        self.is_highlighted = False
    
    def get_state(self) -> Dict:
        """获取组件状态"""
        return self.state
    
    def set_state(self, new_state: Dict):
        """设置组件状态"""
        self.state = new_state
        self.component_type = new_state.get('type', self.component_type)
        self.update()
    
    def set_highlighted(self, highlighted: bool):
        """设置高亮状态"""
        if self.is_highlighted != highlighted:
            self.is_highlighted = highlighted
            self.update()
    
    def boundingRect(self) -> QRectF:
        """根据组件类型计算边界矩形"""
        if self.component_type == 'rect':
            w, h = self.state['size']
            return QRectF(-w/2, -h/2, w, h)
        
        elif self.component_type == 'circle':
            if 'radius' in self.state:
                r = self.state['radius']
            else:
                size = self.state['size']
                r = size[0] / 2 if isinstance(size, (list, tuple)) else size / 2
            return QRectF(-r, -r, 2*r, 2*r)
        
        elif self.component_type == 'capsule':
            length, width = self.state['size']
            return QRectF(-length/2, -width/2, length, width)
        
        elif self.component_type == 'radiator':
            start_x, start_y = self.state['start_point']
            end_x, end_y = self.state['end_point']
            line_width = 8
            min_x = min(start_x, end_x) - line_width/2
            max_x = max(start_x, end_x) + line_width/2
            min_y = min(start_y, end_y) - line_width/2
            max_y = max(start_y, end_y) + line_width/2
            return QRectF(min_x, min_y, max_x - min_x, max_y - min_y)
        
        else:  # 默认矩形
            w, h = self.state.get('size', [50, 50])
            return QRectF(-w/2, -h/2, w, h)
    
    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget):
        """根据组件类型绘制"""
        if self.component_type == 'rect':
            self._draw_rectangle(painter, option)
        elif self.component_type == 'circle':
            self._draw_circle(painter, option)
        elif self.component_type == 'capsule':
            self._draw_capsule(painter, option)
        elif self.component_type == 'radiator':
            self._draw_radiator(painter, option)
        else:
            self._draw_rectangle(painter, option)  # 默认绘制矩形
    
    def _draw_rectangle(self, painter: QPainter, option: QStyleOptionGraphicsItem):
        """绘制矩形"""
        w, h = self.state['size']
        rect = QRectF(-w/2, -h/2, w, h)
        
        # 设置颜色
        painter.setPen(QPen(QColor(*Colors.RECT_BORDER), 1))
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setBrush(QColor(*Colors.RECT_SELECTED))
        else:
            painter.setBrush(QColor(*Colors.RECT_FILL))
        
        painter.drawRect(rect)
        self._draw_highlight_border(painter, rect)
        self._draw_power_label(painter, rect)
    
    def _draw_circle(self, painter: QPainter, option: QStyleOptionGraphicsItem):
        """绘制圆形"""
        if 'radius' in self.state:
            r = self.state['radius']
        else:
            size = self.state['size']
            r = size[0] / 2 if isinstance(size, (list, tuple)) else size / 2
        
        rect = QRectF(-r, -r, 2*r, 2*r)
        
        # 设置颜色
        painter.setPen(QPen(QColor(*Colors.CIRCLE_BORDER), 1))
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setBrush(QColor(*Colors.CIRCLE_SELECTED))
        else:
            painter.setBrush(QColor(*Colors.CIRCLE_FILL))
        
        painter.drawEllipse(rect)
        self._draw_highlight_border(painter, rect, is_circle=True)
        self._draw_power_label(painter, rect)
    
    def _draw_capsule(self, painter: QPainter, option: QStyleOptionGraphicsItem):
        """绘制胶囊"""
        length, width = self.state['size']
        
        # 设置颜色
        painter.setPen(QPen(QColor(*Colors.CAPSULE_BORDER), 1))
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setBrush(QColor(*Colors.CAPSULE_SELECTED))
        else:
            painter.setBrush(QColor(*Colors.CAPSULE_FILL))
        
        # 创建胶囊路径
        capsule_path = QPainterPath()
        radius = width / 2
        capsule_rect = QRectF(-length/2, -width/2, length, width)
        capsule_path.addRoundedRect(capsule_rect, radius, radius)
        
        painter.drawPath(capsule_path)
        
        if self.is_highlighted:
            painter.setPen(QPen(QColor(*Colors.HIGHLIGHT_BORDER), 3))
            painter.setBrush(QColor(0, 0, 0, 0))
            painter.drawPath(capsule_path)
        
        self._draw_power_label(painter, capsule_rect)
    
    def _draw_radiator(self, painter: QPainter, option: QStyleOptionGraphicsItem):
        """绘制散热器（线段）"""
        start_x, start_y = self.state['start_point']
        end_x, end_y = self.state['end_point']
        
        # 设置线条样式
        line_width = 8
        painter.setPen(QPen(QColor(*Colors.RADIATOR_BORDER), line_width))
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(QPen(QColor(*Colors.RADIATOR_SELECTED), line_width))
        
        # 绘制线段
        painter.drawLine(QPointF(start_x, start_y), QPointF(end_x, end_y))
        
        # 高亮效果
        if self.is_highlighted:
            painter.setPen(QPen(QColor(*Colors.HIGHLIGHT_BORDER), line_width + 4))
            painter.drawLine(QPointF(start_x, start_y), QPointF(end_x, end_y))
        
        # 功率标签（在线段中点）
        center_x = (start_x + end_x) / 2
        center_y = (start_y + end_y) / 2
        label_rect = QRectF(center_x - 25, center_y - 10, 50, 20)
        self._draw_power_label(painter, label_rect)
    
    def _draw_highlight_border(self, painter: QPainter, rect: QRectF, is_circle: bool = False):
        """绘制高亮边框"""
        if self.is_highlighted:
            painter.setPen(QPen(QColor(*Colors.HIGHLIGHT_BORDER), 3))
            painter.setBrush(QColor(0, 0, 0, 0))  # 透明填充
            if is_circle:
                painter.drawEllipse(rect)
            else:
                painter.drawRect(rect)
    
    def _draw_power_label(self, painter: QPainter, rect: QRectF):
        """绘制功率标签"""
        power = self.state.get('power', 0)
        if power > 0:
            painter.setFont(self.font)
            painter.setPen(QPen(QColor(0, 0, 0), 1))
            power_text = f"{power:.1f}Wm⁻²"
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, power_text)
    
    # === 拖拽处理方法（保持不变） ===
    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = True
            self.drag_start_pos = event.pos()
            
            # 触发组件选择事件
            # try:
            from data_bridge.data_synchronizer import get_data_synchronizer
            data_sync = get_data_synchronizer()
            component_id = self.state.get('id')
            if component_id:
                print(f"[ComponentItem] 图形点击触发选择: {component_id}")
                data_sync.handle_component_selection(component_id)
            # except Exception as e:
            #     print(f"[ComponentItem] 选择事件失败: {e}")
        
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.is_dragging and self.drag_start_pos:
            super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = False
            
            # 同步位置到数据管理器
            try:
                from data_bridge.data_synchronizer import get_data_synchronizer
                data_sync = get_data_synchronizer()
                data_sync.handle_component_move(self.state.get('id'), self.pos())
            except Exception as e:
                print(f"[ComponentItem] 位置同步失败: {e}")
        
        super().mouseReleaseEvent(event)


class SensorItem(ComponentItem):
    """传感器专用组件 - 功能差异较大，保持独立"""
    
    def __init__(self, element_state: Dict):
        super().__init__(element_state)
        self.component_type = 'sensor'
    
    def boundingRect(self) -> QRectF:
        """传感器边界矩形"""
        size = self.state.get('size', 10)  # 传感器通常是固定大小
        return QRectF(-size/2, -size/2, size, size)
    
    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget):
        """绘制传感器"""
        size = self.state.get('size', 10)
        rect = QRectF(-size/2, -size/2, size, size)
        
        # 传感器特殊样式
        painter.setPen(QPen(QColor(*Colors.SENSOR_BORDER), 2))
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setBrush(QColor(*Colors.SENSOR_SELECTED))
        else:
            painter.setBrush(QColor(*Colors.SENSOR_FILL))
        
        painter.drawEllipse(rect)
        self._draw_highlight_border(painter, rect, is_circle=True)
        
        # 传感器标签（显示温度值）
        temperature = self.state.get('temperature', 0)
        if temperature > 0:
            painter.setFont(self.font)
            painter.setPen(QPen(QColor(0, 0, 0), 1))
            temp_text = f"{temperature:.1f}K"
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, temp_text)


def create_component_item(element_state: Dict):
    """元件工厂函数 - 简化版本"""
    element_type = element_state.get('type', 'rect')
    
    if element_type == 'sensor':
        return SensorItem(element_state)
    else:
        return ComponentItem(element_state)
