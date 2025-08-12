"""
数据管理模块
"""

from data.component_manager import ComponentManager, get_component_manager
from data.data_synchronizer import DataSynchronizer, get_data_synchronizer
from data.console_output_redirect import ConsoleOutputManager, get_output_manager

__all__ = [
    'ComponentManager', 'get_component_manager',
    'DataSynchronizer', 'get_data_synchronizer', 
    'ConsoleOutputManager', 'get_output_manager'
]
