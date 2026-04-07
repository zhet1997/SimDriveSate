"""
文件操作工具

提供JSON文件的读写功能
"""

import json
import yaml
from typing import Any, Dict


def save_json(data: Dict[str, Any], filepath: str, indent: int = 2) -> None:
    """
    保存数据为JSON文件
    
    Args:
        data: 要保存的数据
        filepath: 文件路径
        indent: 缩进空格数
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(filepath: str) -> Dict[str, Any]:
    """
    从JSON文件加载数据
    
    Args:
        filepath: 文件路径
    
    Returns:
        Dict[str, Any]: 加载的数据
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)
    
    
def load_config(config_path: str) -> dict:
    """
    加载简化版 YAML 配置文件
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    # 验证必需字段
    required_fields = ['channel_mapping', 'dim_exponents', 'q0_extraction', 'bounds', 'data_format']
    for field in required_fields:
        if field not in cfg:
            raise ValueError(f"配置文件缺少必需字段: {field}")
    return cfg


