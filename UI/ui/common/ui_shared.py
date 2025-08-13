"""
UI共享模块 - 统一的常量、样式和工具函数
整合了原 ui_constants.py 和 ui_utils.py 的所有功能
"""

import io
import random
from typing import Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt
from PyQt6.QtGui import QPixmap, QImage, QFont, QFontDatabase
from PyQt6.QtCore import QRectF

# ==================== 常量和配置定义 ====================

# 应用配置常量
SCENE_SCALE = 4000  # 每米4000像素 - 适配0.1×0.1米精密布局域
DEFAULT_LAYOUT_SIZE = (0.1, 0.1)  # 默认布局尺寸（米）- 匹配微型卫星组件精密设计
DEFAULT_THERMAL_CONDUCTIVITY = 100.0  # 默认热导率
DEFAULT_MESH_RESOLUTION = 50  # 默认网格分辨率
GRID_INTERVAL_METERS = 0.01  # 网格间隔（米）- 10mm精密网格适配小尺寸元件

# 组件尺寸限制
MIN_COMPONENT_SIZE = 10  # 最小组件尺寸（像素）
POWER_RANGE = (0.0, 10000.0)  # 功率范围（瓦特）
DEFAULT_POWER_RANGE = (500.0, 15000.0)  # 默认随机功率范围

# 字体配置
DEFAULT_FONT_FAMILY = "Arial, sans-serif"
DEFAULT_FONT_SIZE = 10
COMPONENT_FONT_SIZE = 10
UI_FONT_SIZE = 11

# 颜色定义
class Colors:
    # 组件颜色
    RECT_BORDER = (0, 0, 255)  # 蓝色
    RECT_FILL = (173, 216, 230, 150)  # 淡蓝色填充
    RECT_SELECTED = (100, 100, 255, 150)  # 选中蓝色
    
    CIRCLE_BORDER = (255, 0, 0)  # 红色
    CIRCLE_FILL = (255, 182, 193, 150)  # 浅红色填充
    CIRCLE_SELECTED = (255, 100, 100, 150)  # 选中红色
    
    CAPSULE_BORDER = (0, 128, 0)  # 绿色
    CAPSULE_FILL = (144, 238, 144, 150)  # 浅绿色填充
    CAPSULE_SELECTED = (100, 255, 100, 150)  # 选中绿色
    
    # 高亮边框颜色
    HIGHLIGHT_BORDER = (255, 255, 0)  # 黄色高亮边框
    
    # 散热器颜色
    RADIATOR_BORDER = (128, 0, 128)  # 紫色
    RADIATOR_FILL = (221, 160, 221, 150)  # 浅紫色填充
    RADIATOR_SELECTED = (200, 100, 200, 150)  # 选中紫色
    
    # 测点颜色
    SENSOR_BORDER = (255, 165, 0)  # 橙色
    SENSOR_FILL = (255, 218, 185, 200)  # 浅橙色填充
    SENSOR_SELECTED = (255, 140, 0, 200)  # 选中橙色
    
    # UI颜色
    GRID_LINE = (200, 200, 200)  # 网格线颜色
    GRID_LABEL = (100, 100, 100)  # 网格标签颜色
    BORDER_LINE = (0, 0, 0)  # 边界线颜色
    PREVIEW_LINE = "red"  # 预览线颜色
    TEXT_COLOR = (0, 0, 0)  # 文本颜色

# 样式表定义
class StyleSheets:
    # 绘制模式按钮样式（优化为网格布局）
    DRAW_BUTTON_BASE = """
        QPushButton {{
            padding: 8px 12px;
            font-size: 11px;
            border: 2px solid {border_color};
            border-radius: 6px;
            background-color: #ecf0f1;
            margin: 2px;
            text-align: center;
        }}
        QPushButton:checked {{
            background-color: {border_color};
            color: white;
            font-weight: bold;
        }}
        QPushButton:hover {{
            background-color: #bdc3c7;
        }}
    """
    
    RECT_BUTTON = DRAW_BUTTON_BASE.format(border_color="#3498db")
    CIRCLE_BUTTON = DRAW_BUTTON_BASE.format(border_color="#e74c3c")
    CAPSULE_BUTTON = DRAW_BUTTON_BASE.format(border_color="#27ae60")
    RADIATOR_BUTTON = DRAW_BUTTON_BASE.format(border_color="#9b59b6")
    
    # 通用绘制模式按钮样式（用于传感器按钮等）
    DRAWING_MODE_BUTTON = DRAW_BUTTON_BASE.format(border_color="#f39c12")
    
    # SDF控制样式
    SDF_CHECKBOX = """
        QCheckBox {
            font-size: 11px;
            margin: 5px;
            padding: 5px;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
        }
    """
    
    SDF_UPDATE_BUTTON = """
        QPushButton {
            padding: 8px;
            font-size: 11px;
            border: 2px solid #9b59b6;
            border-radius: 6px;
            background-color: #ecf0f1;
            margin: 5px;
        }
        QPushButton:hover {
            background-color: #9b59b6;
            color: white;
        }
    """
    
    # 组件列表样式
    SCROLL_AREA = """
        QScrollArea {
            border: 1px solid #bdc3c7;
            border-radius: 5px;
            background-color: #ffffff;
            margin: 5px;
        }
    """
    
    COMPONENT_EDITOR_FRAME = """
        QFrame {
            border: 1px solid #bdc3c7;
            border-radius: 5px;
            background-color: #f8f9fa;
            margin: 2px;
            padding: 5px;
        }
    """
    
    POWER_SPINBOX = """
        QDoubleSpinBox {
            font-size: 10px;
            padding: 2px;
            border: 1px solid #bdc3c7;
            border-radius: 3px;
        }
    """
    
    # 通用属性编辑器样式
    PROPERTY_EDITOR = POWER_SPINBOX
    
    # 分隔线样式
    SEPARATOR = "margin: 15px 5px;"
    
    # 属性表格样式
    PROPERTY_TABLE = """
        QTableWidget {
            background-color: #ffffff;
            border: 1px solid #bdc3c7;
            border-radius: 3px;
            font-size: 10px;
            gridline-color: #ecf0f1;
        }
        QTableWidget::item {
            padding: 3px;
            border-bottom: 1px solid #ecf0f1;
        }
        QTableWidget::item:selected {
            background-color: #3498db;
            color: white;
        }
        QHeaderView::section {
            background-color: #34495e;
            color: white;
            padding: 4px;
            border: none;
            font-weight: bold;
        }
    """
    
    # 标签样式
    SECTION_LABEL = "font-weight: bold; font-size: 14px; margin: 10px;"
    COMPONENT_TITLE = "font-weight: bold; font-size: 11px; color: #2c3e50;"
    COMPONENT_INFO = "font-size: 10px; color: #7f8c8d;"
    POWER_LABEL = "font-size: 10px; font-weight: bold;"
    NO_COMPONENTS_LABEL = "color: #7f8c8d; font-style: italic; padding: 20px;"
    
    # 标签页样式（优化简化标签显示）
    TAB_WIDGET = """
        QTabWidget::pane {
            border: 1px solid #bdc3c7;
            border-radius: 5px;
            background-color: #ffffff;
        }
        QTabBar::tab {
            background-color: #ecf0f1;
            border: 1px solid #bdc3c7;
            padding: 6px 12px;
            margin-right: 1px;
            border-top-left-radius: 5px;
            border-top-right-radius: 5px;
            min-width: 40px;
            font-size: 12px;
            font-weight: bold;
        }
        QTabBar::tab:selected {
            background-color: #3498db;
            color: white;
        }
        QTabBar::tab:hover {
            background-color: #bdc3c7;
        }
    """
    
    # 温度重构按钮样式
    TEMP_RECONSTRUCTION_BUTTON = """
        QPushButton {
            padding: 10px;
            font-size: 12px;
            border: 2px solid #e67e22;
            border-radius: 6px;
            background-color: #ecf0f1;
            margin: 5px;
        }
        QPushButton:hover {
            background-color: #e67e22;
            color: white;
        }
        QPushButton:pressed {
            background-color: #d35400;
        }
    """
    
    # 删除按钮样式
    DELETE_COMPONENT_BUTTON = """
        QPushButton {
            padding: 5px 10px;
            font-size: 10px;
            border: 1px solid #e74c3c;
            border-radius: 4px;
            background-color: #ffffff;
            color: #e74c3c;
            margin: 2px;
        }
        QPushButton:hover {
            background-color: #e74c3c;
            color: white;
        }
    """
    
    # 通用删除按钮样式（传感器等）
    DELETE_BUTTON = DELETE_COMPONENT_BUTTON

# SDF配置
class SDFConfig:
    GRID_MULTIPLIER = 5  # SDF网格分辨率倍数
    COLORMAP = 'coolwarm'  # SDF颜色映射
    ALPHA = 0.6  # SDF透明度
    INTERPOLATION = 'nearest'  # 插值方法
    DPI = 100  # 图像DPI
    Z_VALUE = -1  # SDF背景层级

# 图标和文本标签
class Icons:
    # 绘制模式文本标签（不再使用emoji）
    DRAW_MODES = {
        'rect': 'Rectangle',
        'circle': 'Circle', 
        'capsule': 'Capsule',
        'radiator': 'Radiator'
    }
    
    # 工具栏文本标签（不再使用emoji）
    LOAD_FILE = 'Load'
    SAVE_FILE = 'Save'
    DELETE = 'Delete'
    UPDATE_SDF = 'Update'
    SHOW_SDF = 'Show'
    NONE_MODE = 'None'
    ADD_SENSOR = 'Add Sensor'
    EXECUTE_RECONSTRUCTION = 'Execute'

# 组件名称映射
class ComponentNames:
    DISPLAY_NAMES = {
        'rect': 'Rectangle',
        'circle': 'Circle',
        'capsule': 'Capsule',
        'radiator': 'Radiator'
    }
    
    # 元件类型图标映射（用于简化标签页标题）
    COMPONENT_TYPE_ICONS = {
        'rect': '🔲',
        'circle': '⭕',
        'capsule': '💊',
        'radiator': '📐'
    }

# ==================== 工具函数定义 ====================

def pixels_to_meters(pixels: float, scene_scale: float = SCENE_SCALE) -> float:
    """将像素坐标转换为米单位"""
    return pixels / scene_scale


def meters_to_pixels(meters: float, scene_scale: float = SCENE_SCALE) -> float:
    """将米单位转换为像素坐标"""
    return meters * scene_scale


def convert_coords_to_meters(coords: Tuple[float, float], scene_scale: float = SCENE_SCALE) -> Tuple[float, float]:
    """将坐标从像素转换为米"""
    x, y = coords
    return (x / scene_scale, y / scene_scale)


def convert_coords_to_pixels(coords: Tuple[float, float], scene_scale: float = SCENE_SCALE) -> Tuple[float, float]:
    """将坐标从米转换为像素"""
    x, y = coords
    return (x * scene_scale, y * scene_scale)


def convert_size_to_meters(size, scene_scale: float = SCENE_SCALE):
    """将尺寸从像素转换为米"""
    if isinstance(size, (list, tuple)):
        return tuple(s / scene_scale for s in size)
    else:
        return size / scene_scale


def convert_size_to_pixels(size, scene_scale: float = SCENE_SCALE):
    """将尺寸从米转换为像素"""
    if isinstance(size, (list, tuple)):
        return tuple(s * scene_scale for s in size)
    else:
        return size * scene_scale


def generate_random_power(min_power: float = None, max_power: float = None) -> float:
    """生成随机功率值"""
    if min_power is None:
        min_power = DEFAULT_POWER_RANGE[0]
    if max_power is None:
        max_power = DEFAULT_POWER_RANGE[1]
    return random.uniform(min_power, max_power)


def create_circle_rect_from_drag(start_point, current_point) -> QRectF:
    """根据拖拽创建圆形的边界矩形（以中心为圆心）"""
    # 获取拖拽矩形
    rect = QRectF(start_point, current_point).normalized()
    
    # 使用较短边作为直径，保持圆形
    size = min(rect.width(), rect.height())
    
    # 计算圆形应该放置的位置（以拖拽矩形中心为圆心）
    center_x = rect.center().x()
    center_y = rect.center().y()
    radius = size / 2
    
    return QRectF(center_x - radius, center_y - radius, size, size)


def create_matplotlib_figure(data_array: np.ndarray, scene_width: float, scene_height: float, 
                            colormap: str = 'coolwarm', alpha: float = 0.6, 
                            interpolation: str = 'nearest', 
                            colorbar_label: str = 'Value', 
                            show_colorbar: bool = True) -> QPixmap:
    """
    通用的matplotlib图像创建函数，支持SDF、温度场等多种数据可视化
    
    Args:
        data_array: 要可视化的数据数组
        scene_width: 场景宽度（像素）
        scene_height: 场景高度（像素）
        colormap: 颜色映射名称
        alpha: 透明度
        interpolation: 插值方法
        colorbar_label: 色条标签
        show_colorbar: 是否显示色条
    
    Returns:
        QPixmap: 转换后的图像
    """
    # 使用graphics模块的统一图像接口
    from graphics import get_graphics_manager
    graphics_manager = get_graphics_manager()
    
    # 通过graphics管理器创建图像
    return graphics_manager.create_matplotlib_figure(
        data_array=data_array,
        scene_width=scene_width,
        scene_height=scene_height,
        colormap=colormap,
        alpha=alpha,
        interpolation=interpolation,
        colorbar_label=colorbar_label,
        show_colorbar=show_colorbar
    )


def create_sdf_figure(sdf_array: np.ndarray, scene_width: float, scene_height: float) -> QPixmap:
    """创建SDF图像（向后兼容的封装函数）"""
    from graphics import get_graphics_manager
    graphics_manager = get_graphics_manager()
    return graphics_manager.create_sdf_background(sdf_array, scene_width, scene_height)


def create_temperature_figure(temp_array: np.ndarray, scene_width: float, scene_height: float) -> QPixmap:
    """创建温度场图像（泰森多边形风格）"""
    from graphics import get_graphics_manager
    graphics_manager = get_graphics_manager()
    return graphics_manager.create_temperature_background(temp_array, scene_width, scene_height)


def convert_component_to_meters(component_state: Dict, scene_scale: float = SCENE_SCALE) -> Dict:
    """将组件状态中的坐标和尺寸转换为米单位"""
    state = component_state.copy()
    
    # 转换坐标
    coords = state['coords']
    state['coords'] = convert_coords_to_meters(coords, scene_scale)
    
    # 转换尺寸（只有物理组件有size属性）
    if state['type'] in ['rect', 'circle', 'capsule']:
        if state['type'] == 'circle':
            state['size'] = convert_size_to_meters(state['size'], scene_scale)
        else:
            size = state['size']
            state['size'] = convert_size_to_meters(size, scene_scale)
    
    # 散热器组件需要转换起始点和终点
    if state['type'] == 'radiator':
        state['start_point'] = convert_coords_to_meters(state['start_point'], scene_scale)
        state['end_point'] = convert_coords_to_meters(state['end_point'], scene_scale)
    
    # 传感器组件不需要额外转换（只有coords和temperature）
    
    return state


def setup_application_font(family: str = None, size: int = None):
    """设置应用程序字体，支持中文和emoji显示"""
    # 获取系统可用字体
    available_fonts = QFontDatabase.families()
    
    # 首选字体列表（基于系统实际可用字体优化）
    preferred_fonts = [
        "Noto Sans CJK SC",           # Google Noto 简体中文（最佳选择）
        "WenQuanYi Micro Hei",        # 文泉驿微米黑（开源中文字体）
        "WenQuanYi Zen Hei",          # 文泉驿正黑
        "Microsoft YaHei UI",         # Windows 微软雅黑
        "PingFang SC",                # macOS 苹方简体
        "Source Han Sans SC",         # Adobe 思源黑体
        "Arial Unicode MS",           # Unicode 支持
        "SimHei", "SimSun"            # Windows 默认中文字体
    ]
    
    # 通用Unicode字体回退（适用于WSL等环境）
    universal_fonts = [
        "DejaVu Sans", "Liberation Sans", "FreeSans", "Arial", "Helvetica", "sans-serif"
    ]
    
    # 构建实际可用的字体链
    font_chain = []
    
    # 添加首选字体（如果可用）
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            font_chain.append(font_name)
    
    # 添加通用字体
    for font_name in universal_fonts:
        if font_name in available_fonts:
            font_chain.append(font_name)
    
    # 如果没有找到任何字体，使用系统默认
    if not font_chain:
        font_chain = ["sans-serif"]
    
    # 创建字体
    font = QFont()
    if len(font_chain) == 1:
        font.setFamily(font_chain[0])
    else:
        font.setFamilies(font_chain)  # Qt6 支持字体回退链
    
    font.setPointSize(size or DEFAULT_FONT_SIZE)
    
    # 启用抗锯齿和亚像素渲染（提高显示质量）
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    
    return font


def create_component_font(size: int = None):
    """创建组件专用字体，支持中文显示"""
    # 获取可用字体
    available_fonts = QFontDatabase.families()
    
    # 组件字体优先级（简洁版）
    preferred_fonts = [
        "Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
        "Microsoft YaHei UI", "DejaVu Sans", "Arial", "sans-serif"
    ]
    
    # 构建可用字体链
    font_chain = []
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            font_chain.append(font_name)
    
    if not font_chain:
        font_chain = ["sans-serif"]
    
    font = QFont()
    if len(font_chain) == 1:
        font.setFamily(font_chain[0])
    else:
        font.setFamilies(font_chain)
    
    font.setPointSize(size or COMPONENT_FONT_SIZE)
    return font


def format_position_text(coords: Tuple[float, float], scene_scale: float = SCENE_SCALE) -> str:
    """格式化位置文本显示"""
    meters_coords = convert_coords_to_meters(coords, scene_scale)
    return f"Position: ({meters_coords[0]:.2f}, {meters_coords[1]:.2f})m"


def format_size_text(component_type: str, size, scene_scale: float = SCENE_SCALE) -> str:
    """格式化尺寸文本显示"""
    if component_type == 'circle':
        meters_size = convert_size_to_meters(size, scene_scale)
        return f"Radius: {meters_size:.2f}m"
    else:
        meters_size = convert_size_to_meters(size, scene_scale)
        return f"Size: {meters_size[0]:.2f}×{meters_size[1]:.2f}m"


def format_temperature_text(temperature: float) -> str:
    """格式化温度文本显示"""
    return f"Temperature: {temperature:.1f}°C"


def validate_drawing_bounds(rect: QRectF, scene_rect: QRectF) -> bool:
    """验证绘制区域是否在场景边界内"""
    return scene_rect.contains(rect)


def calculate_sdf_grid_shape(layout_size: Tuple[float, float]) -> Tuple[int, int]:
    """计算SDF网格形状"""
    # 计算与Qt网格匹配的SDF分辨率
    grid_resolution = int(layout_size[0] / GRID_INTERVAL_METERS) * SDFConfig.GRID_MULTIPLIER
    return (grid_resolution, grid_resolution)


# ==================== 模块导出接口 ====================

__all__ = [
    # 常量和配置
    'SCENE_SCALE', 'DEFAULT_LAYOUT_SIZE', 'DEFAULT_THERMAL_CONDUCTIVITY',
    'DEFAULT_MESH_RESOLUTION', 'GRID_INTERVAL_METERS', 'MIN_COMPONENT_SIZE',
    'POWER_RANGE', 'DEFAULT_POWER_RANGE', 'DEFAULT_FONT_FAMILY', 
    'DEFAULT_FONT_SIZE', 'COMPONENT_FONT_SIZE', 'UI_FONT_SIZE',
    
    # 类
    'Colors', 'StyleSheets', 'SDFConfig', 'Icons', 'ComponentNames',
    
    # 坐标转换函数
    'pixels_to_meters', 'meters_to_pixels', 'convert_coords_to_meters',
    'convert_coords_to_pixels', 'convert_size_to_meters', 'convert_size_to_pixels',
    
    # 工具函数
    'generate_random_power', 'create_circle_rect_from_drag', 'convert_component_to_meters',
    'setup_application_font', 'create_component_font', 'format_position_text', 
    'format_size_text', 'format_temperature_text', 'validate_drawing_bounds',
    'calculate_sdf_grid_shape',
    
    # 图像相关函数
    'create_matplotlib_figure', 'create_sdf_figure', 'create_temperature_figure'
]
