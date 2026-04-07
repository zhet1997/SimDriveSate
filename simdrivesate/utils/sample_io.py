"""
样本读写工具模块

提供统一的样本定义文件读写接口
"""

import logging
from pathlib import Path
from typing import Optional, List
import re

logger = logging.getLogger(__name__)

# 导入 SampleDefinition
try:
    from simdrivesate.layout.sample_def import SampleDefinition
    SAMPLE_DEFINITION_AVAILABLE = True
except ImportError:
    SAMPLE_DEFINITION_AVAILABLE = False
    logger.warning("SampleDefinition not available. Some functions may not work.")


def load_sample_definition(sample_dir: str) -> Optional['SampleDefinition']:
    """
    加载样本定义
    
    Args:
        sample_dir: 样本目录路径
    
    Returns:
        SampleDefinition对象，如果加载失败返回None
    """
    if not SAMPLE_DEFINITION_AVAILABLE:
        logger.error("SampleDefinition class not available")
        return None
    
    sample_path = Path(sample_dir)
    json_file = sample_path / "sample_definition.json"
    
    if not json_file.exists():
        logger.warning(f"sample_definition.json not found in {sample_dir}")
        return None
    
    try:
        return SampleDefinition.from_json(str(json_file))
    except Exception as e:
        logger.error(f"Failed to load sample definition from {json_file}: {e}")
        return None


def save_sample_definition(definition: 'SampleDefinition', sample_dir: str) -> bool:
    """
    保存样本定义
    
    Args:
        definition: SampleDefinition对象
        sample_dir: 样本目录路径
    
    Returns:
        是否保存成功
    """
    if not SAMPLE_DEFINITION_AVAILABLE:
        logger.error("SampleDefinition class not available")
        return False
    
    sample_path = Path(sample_dir)
    sample_path.mkdir(parents=True, exist_ok=True)
    
    json_file = sample_path / "sample_definition.json"
    
    try:
        definition.to_json(str(json_file))
        logger.info(f"Saved sample definition to {json_file}")
        return True
    except Exception as e:
        logger.error(f"Failed to save sample definition to {json_file}: {e}")
        return False
    
    
def get_existing_sample_ids(root_dir: Path, pattern: str = r"sample_(\d+)") -> List[int]:
    """
    扫描目录并返回所有存在的样本编号
    
    Args:
        root_dir: 数据集根目录
        pattern: 样本目录命名正则表达式
    
    Returns:
        List[int]: 排序后的样本ID列表
    """
    root_dir = Path(root_dir)
    sample_pattern = re.compile(pattern)
    sample_ids = []
    
    for item in root_dir.iterdir():
        if item.is_dir():
            match = sample_pattern.match(item.name)
            if match:
                try:
                    sample_id = int(match.group(1))
                    sample_ids.append(sample_id)
                except ValueError:
                    continue
    
    return sorted(list(set(sample_ids)))
