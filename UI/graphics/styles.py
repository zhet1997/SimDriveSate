"""
图形样式配置 - 统一的样式管理
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class GraphicsStyle:
    """图形样式配置"""
    colormap: str = "viridis"
    alpha: float = 0.8
    show_colorbar: bool = True
    colorbar_label: str = "Value"
    title: str = ""
    dpi: int = 100


class StylePresets:
    """预设样式库"""
    
    @staticmethod
    def thermal() -> GraphicsStyle:
        """温度场样式"""
        return GraphicsStyle(
            colormap="plasma",
            alpha=0.85,
            show_colorbar=False,  # 背景温度场不显示colorbar，避免尺寸不匹配
            colorbar_label="温度 (K)",
            title="温度场分布"
        )
    
    @staticmethod
    def sdf() -> GraphicsStyle:
        """SDF场样式"""
        return GraphicsStyle(
            colormap="RdBu",
            alpha=0.7,
            show_colorbar=False,  # SDF背景不显示colorbar，避免尺寸不匹配
            colorbar_label="距离 (m)",
            title="有符号距离场"
        )
    
    @staticmethod
    def minimal() -> GraphicsStyle:
        """简洁样式"""
        return GraphicsStyle(
            colormap="jet",
            alpha=0.8,
            show_colorbar=False,
            title=""
        )


# 可视化常量
class GraphicsConstants:
    """图形常量"""
    DEFAULT_DPI = 100
    DEFAULT_ALPHA = 0.8
    COLORBAR_FRACTION = 0.046
    MAX_FIGURE_SIZE = (20, 20)
    MIN_FIGURE_SIZE = (2, 2)
