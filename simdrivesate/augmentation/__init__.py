"""
数据增强模块

基于量纲分析的数据增强功能，包括：
- 量纲分析和正交基计算
- 数据变换和映射
- 变换验证（含可选求解器验证）
- 批量数据增强
"""

from .dimensional_analysis import (
    define_dimensional_constraints,
    find_orthogonal_basis,
    calculate_alpha_vector,
    calculate_scaling_factors,
    get_dimensional_basis_info
)

from .dimensional_transform import (
    map_to_scaled_config,
    map_to_scaled_temperature,
    map_to_scaled_heat_source,
    transform_sample,
    inverse_transform_temperature,
    verify_transform_consistency
)

from .validation import (
    validate_transformation,
    compute_residual,
    solve_and_compare,
    check_physical_constraints
)

from .batch_augmentation import (
    apply_coefficient_groups,
    augment_dataset,
    filter_valid_transforms,
    generate_coefficient_grid
)

__all__ = [
    # 量纲分析
    "define_dimensional_constraints",
    "find_orthogonal_basis",
    "calculate_alpha_vector",
    "calculate_scaling_factors",
    "get_dimensional_basis_info",
    
    # 数据变换
    "map_to_scaled_config",
    "map_to_scaled_temperature",
    "map_to_scaled_heat_source",
    "transform_sample",
    "inverse_transform_temperature",
    "verify_transform_consistency",
    
    # 验证
    "validate_transformation",
    "compute_residual",
    "solve_and_compare",
    "check_physical_constraints",
    
    # 批量增强
    "apply_coefficient_groups",
    "augment_dataset",
    "filter_valid_transforms",
    "generate_coefficient_grid",
]


