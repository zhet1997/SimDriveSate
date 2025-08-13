"""
UI通用工具模块 - 统一的共享模块
"""

from .ui_shared import *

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
