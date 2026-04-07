"""
布局生成模块

提供多种布局算法，用于在二维平面上放置电子元件，支持：
- 矩形（rect）
- 圆形（circle）
- 胶囊形（capsule）

主要类：
- SeqLS: 序列布局算法
- LayoutInterface: 布局接口基类
"""

from .seq_ls import SeqLS
from .interfaces import LayoutInterface, LayoutConfig, LayoutResult
from .sample_def import SampleDefinition

__all__ = [
    "SeqLS",
    "LayoutInterface",
    "LayoutConfig",
    "LayoutResult",
    "SampleDefinition",
]

