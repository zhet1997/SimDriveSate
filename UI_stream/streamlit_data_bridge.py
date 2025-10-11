"""
Streamlit数据桥接适配器
确保Streamlit版本能够正确集成原有的三层数据架构
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

class StreamlitDataBridge:
    """Streamlit数据桥接适配器类"""
    
    def __init__(self):
        """初始化数据桥接适配器"""
        self.ui_dir = None
        self.component_manager = None
        self.data_synchronizer = None
        self.data_converter = None
        self._setup_ui_path()
    
    def _setup_ui_path(self):
        """设置UI模块路径"""
        # 获取UI目录路径
        current_dir = Path(__file__).parent
        self.ui_dir = current_dir.parent / "UI"
        
        # 添加到Python路径
        if str(self.ui_dir) not in sys.path:
            sys.path.insert(0, str(self.ui_dir))
    
    def initialize_data_management(self) -> Dict[str, Any]:
        """初始化数据管理中心"""
        try:
            # 导入原有的数据管理模块
            from data_bridge.component_manager import get_component_manager
            from data_bridge.data_synchronizer import get_data_synchronizer
            from data_bridge.data_converter import DataConverter
            from ui.common import SCENE_SCALE
            
            # 初始化管理器实例
            self.component_manager = get_component_manager()
            self.data_synchronizer = get_data_synchronizer()
            self.data_converter = DataConverter(SCENE_SCALE)
            
            return {
                'success': True,
                'component_manager': self.component_manager,
                'data_synchronizer': self.data_synchronizer,
                'data_converter': self.data_converter,
                'layout_size': (0.1, 0.1),
                'scene_scale': SCENE_SCALE,
                'message': '数据管理中心初始化成功'
            }
            
        except ImportError as e:
            return {
                'success': False,
                'error': f'导入模块失败: {str(e)}',
                'message': '请确保原有UI模块可正常访问'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'初始化失败: {str(e)}',
                'message': '数据管理中心初始化失败'
            }
    
    def validate_ui_modules(self) -> Dict[str, Dict[str, Any]]:
        """验证原有UI模块的可用性"""
        modules_to_check = {
            "数据桥接模块": "data_bridge",
            "组件管理器": "data_bridge.component_manager",
            "数据同步器": "data_bridge.data_synchronizer", 
            "数据转换器": "data_bridge.data_converter",
            "后端接口": "backends.interfaces",
            "UI共享模块": "ui.common",
            "JSON处理器": "data_bridge.json_io"
        }
        
        status = {}
        
        for module_name, module_path in modules_to_check.items():
            try:
                __import__(module_path)
                status[module_name] = {
                    'available': True, 
                    'error': None,
                    'path': module_path
                }
            except ImportError as e:
                status[module_name] = {
                    'available': False, 
                    'error': f'导入错误: {str(e)}',
                    'path': module_path
                }
            except Exception as e:
                status[module_name] = {
                    'available': False, 
                    'error': f'其他错误: {str(e)}',
                    'path': module_path
                }
        
        return status
    
    def get_backend_status(self) -> Dict[str, Dict[str, Any]]:
        """检查计算后端的可用性"""
        backends_to_check = {
            "SDF后端": "backends.interfaces.SDFBackend",
            "热仿真后端": "backends.interfaces.ThermalBackend", 
            "POD预测后端": "backends.pod_temperature_backend.PODTemperatureBackend",
            "Voronoi后端": "backends.interfaces.VoronoiBackend"
        }
        
        status = {}
        
        for backend_name, backend_path in backends_to_check.items():
            try:
                # 尝试导入和实例化
                module_path, class_name = backend_path.rsplit('.', 1)
                module = __import__(module_path, fromlist=[class_name])
                backend_class = getattr(module, class_name)
                
                # 尝试创建实例
                backend_instance = backend_class()
                
                status[backend_name] = {
                    'available': True,
                    'error': None,
                    'class': backend_path
                }
                
            except ImportError as e:
                status[backend_name] = {
                    'available': False,
                    'error': f'导入失败: {str(e)}',
                    'class': backend_path
                }
            except Exception as e:
                status[backend_name] = {
                    'available': False,
                    'error': f'实例化失败: {str(e)}',
                    'class': backend_path
                }
        
        return status
    
    def create_example_components(self) -> List[Dict[str, Any]]:
        """创建示例组件数据"""
        return [
            {
                "type": "rect",
                "center": [0.03, 0.03],
                "width": 0.02,
                "height": 0.015,
                "power": 1500.0
            },
            {
                "type": "circle",
                "center": [0.07, 0.03], 
                "radius": 0.008,
                "power": 1200.0
            },
            {
                "type": "capsule",
                "center": [0.05, 0.07],
                "length": 0.025,
                "width": 0.012,
                "power": 1800.0
            },
            {
                "type": "radiator",
                "center": [0.05, 0.0],
                "start_point": [0.02, 0.0],
                "end_point": [0.08, 0.0],
                "length": 0.06,
                "cooling_temperature": 273.0
            }
        ]
    
    def load_json_data(self, json_data: Any) -> Dict[str, Any]:
        """加载JSON数据到数据管理中心"""
        try:
            if not self.component_manager:
                return {
                    'success': False,
                    'error': '数据管理中心未初始化'
                }
            
            # 清空当前数据
            self.component_manager.clear_all_components()
            
            # 处理JSON数据格式
            if isinstance(json_data, list):
                components = json_data
            elif isinstance(json_data, dict):
                components = json_data.get('components', json_data)
            else:
                return {
                    'success': False,
                    'error': 'JSON数据格式不正确'
                }
            
            # 加载组件数据
            self.component_manager.load_components(components)
            
            return {
                'success': True,
                'count': len(components),
                'message': f'成功加载 {len(components)} 个组件'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'加载失败: {str(e)}'
            }
    
    def export_json_data(self) -> Dict[str, Any]:
        """导出JSON数据"""
        try:
            if not self.data_synchronizer:
                return {
                    'success': False,
                    'error': '数据同步器未初始化'
                }
            
            # 获取JSON格式的组件数据
            json_components = self.data_synchronizer.get_components_for_json_export()
            
            return {
                'success': True,
                'data': json_components,
                'count': len(json_components),
                'message': f'成功导出 {len(json_components)} 个组件'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'导出失败: {str(e)}'
            }
    
    def get_component_summary(self) -> Dict[str, Any]:
        """获取组件摘要信息"""
        try:
            if not self.data_synchronizer:
                return {
                    'success': False,
                    'error': '数据同步器未初始化'
                }
            
            # 获取所有组件
            components = self.data_synchronizer.get_all_components()
            
            # 统计信息
            total_count = len(components)
            type_counts = {}
            total_power = 0
            
            for comp in components:
                comp_type = comp.get('type', 'unknown')
                type_counts[comp_type] = type_counts.get(comp_type, 0) + 1
                
                # 累计功率
                power = comp.get('power', 0)
                if isinstance(power, (int, float)):
                    total_power += power
            
            return {
                'success': True,
                'total_count': total_count,
                'type_counts': type_counts,
                'total_power': total_power,
                'components': components
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'获取摘要失败: {str(e)}'
            }

# 全局实例
_data_bridge = None

def get_streamlit_data_bridge() -> StreamlitDataBridge:
    """获取Streamlit数据桥接适配器实例"""
    global _data_bridge
    if _data_bridge is None:
        _data_bridge = StreamlitDataBridge()
    return _data_bridge
