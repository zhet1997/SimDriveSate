"""
工具模块

提供通用的辅助功能，包括：
- 可视化工具
- 文件操作
- 数据后处理
- 数据集打包
"""

from .visualization import visualize_layout, visualize_layout_from_json
from .file_utils import save_json, load_json
from .postprocessing import (
    generate_component_sdf,
    generate_cooling_sdf,
    generate_coordinate_grids,
    preprocess_sample_from_json,
    batch_preprocess_samples
)
from .dataset_packaging import (
    get_existing_sample_ids,
    analyze_boundary_temperatures,
    process_single_sample_for_ml,
    collect_and_package_dataset,
    load_h5_dataset
)
from .advanced_visualization import (
    plot_dimensional_comparison,
    plot_layout_comparison,
    plot_temperature_comparison,
    plot_heat_source_comparison
)
from .sample_io import (
    load_sample_definition,
    save_sample_definition
)

__all__ = [
    # 可视化
    "visualize_layout",
    "visualize_layout_from_json",
    
    # 高级可视化
    "plot_dimensional_comparison",
    "plot_layout_comparison",
    "plot_temperature_comparison",
    "plot_heat_source_comparison",
    
    # 文件操作
    "save_json",
    "load_json",
    
    # 数据后处理
    "generate_component_sdf",
    "generate_cooling_sdf",
    "generate_coordinate_grids",
    "preprocess_sample_from_json",
    "batch_preprocess_samples",
    
    # 数据集打包
    "get_existing_sample_ids",
    "analyze_boundary_temperatures",
    "process_single_sample_for_ml",
    "collect_and_package_dataset",
    "load_h5_dataset",
    
    # 样本IO
    "load_sample_definition",
    "save_sample_definition",
]

