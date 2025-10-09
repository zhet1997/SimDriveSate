"""
文件操作工具

提供JSON文件的读写功能
"""

import json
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

