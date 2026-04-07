"""
数据集分析模块

提供数据集级别的分析功能，包括：
- t-SNE降维和可视化
- 数据集对比分析
- 特征分布分析
"""

from .tsne_analysis import (
    load_dataset_features,
    apply_pca_preprocessing,
    compute_tsne,
    compare_datasets_tsne,
    analyze_feature_distribution
)

from .visualizations import (
    plot_tsne_comparison,
    plot_dataset_distribution,
    plot_feature_histogram,
    plot_sample_count_comparison,
    save_tsne_statistics
)

from .sample_analysis import (
    analyze_boundary_temperatures, 
    analyze_sdf_channels
)

__all__ = [
    # t-SNE分析
    "load_dataset_features",
    "apply_pca_preprocessing",
    "compute_tsne",
    "compare_datasets_tsne",
    "analyze_feature_distribution",
    
    # 可视化
    "plot_tsne_comparison",
    "plot_dataset_distribution",
    "plot_feature_histogram",
    "plot_sample_count_comparison",
    "save_tsne_statistics",
    
    # 样本分析
    "analyze_boundary_temperatures",
    "analyze_sdf_channels",
]


