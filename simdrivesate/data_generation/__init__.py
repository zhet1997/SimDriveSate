"""
数据生成模块

提供批量数据集生成功能，包括：
- 元件布局生成
- 温度场求解
- 数据保存和可视化
"""

from .interfaces import DataGenerationConfig, DataGenerationResult, GenerationStage
from .generator import DataGenerator
from simdrivesate.layout import SampleDefinition

__all__ = [
    "DataGenerationConfig",
    "DataGenerationResult", 
    "DataGenerator",
    "GenerationStage",
    "SampleDefinition",
]
