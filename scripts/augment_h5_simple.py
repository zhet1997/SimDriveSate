#!/usr/bin/env python3
"""
生成 Buckingham π 增强参数脚本

基于原始数据集和配置文件，为每个样本生成 K 组增强系数（alpha向量）。
输出 alpha.npy 文件，形状为 [N, K, 4]，可用于后续的数据增强。

使用方法:
    python scripts/augment_h5_simple.py \\
        --input dataset.h5 \\
        --config configs/aug_config_simple.yaml \\
        --n_coefficients 8 \\
        --output alpha.npy

作者: AI Assistant
日期: 2025-10-17
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import h5py
import yaml
from tqdm import tqdm

from simdrivesate.utils.file_utils import load_config
from simdrivesate.augmentation import (
    build_dimensional_matrix,
)
from simdrivesate.augmentation.dimensional_analysis import (
    find_orthogonal_basis,
)
from simdrivesate.augmentation.h5_augmentation import (
    sample_etas_for_sample as _sample_etas,
    SamplingConfig,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# 核心函数
# ============================================================================

def extract_q0_all(inputs, cfg: dict) -> np.ndarray:
    """
    批量提取所有样本的特征尺度向量 q0
    Args:
        h5_file: H5 文件句柄
        cfg: 配置字典
    Returns:
        q0s: 所有样本的特征尺度矩阵, shape (N, m)
    """
    
    channel_names = list(cfg['channel_mapping'].keys())
    data_format = cfg['data_format']
    q0_methods = [cfg['q0_extraction'][name] for name in channel_names]
    ch_indices = [cfg['channel_mapping'][name] for name in channel_names]

    N = inputs.shape[0]
    m = len(channel_names)
    q0s = np.zeros((N, m), dtype=np.float64)

    # 批量提取每个通道的q0, 向量化遍历
    # 索引设计映射
    for ch_i, (ch_idx, method) in enumerate(zip(ch_indices, q0_methods)):
        if data_format == 'NHWC':
            # inputs shape: [N, H, W, C]
            data = inputs[:, :, :, ch_idx]
        elif data_format == 'NCHW':
            # inputs shape: [N, C, H, W]
            data = inputs[:, ch_idx, :, :]
        else:
            raise ValueError(f"不支持的数据格式: {data_format}")
        
        # shape: (N, H, W)
        if method == 'mean':
            vals = np.mean(data, axis=(1,2))
        elif method == 'max':
            vals = np.max(data, axis=(1,2))
        elif method == 'min':
            vals = np.min(data, axis=(1,2))
        elif method == 'mean_abs':
            vals = np.mean(np.abs(data), axis=(1,2))
        else:
            raise ValueError(f"不支持的归约方法: {method}")

        q0s[:, ch_i] = vals

    return q0s


def compute_orthogonal_basis() -> np.ndarray:
    """
    计算量纲变换的正交基 B (3x4)
    
    使用热传导问题的量纲约束：
    - 热导率 κ 的量纲保持不变
    - 通过SVD分解构建正交基
    
    Returns:
        B: 正交基矩阵，shape (3, 4)，列向量为 [M, L, t, T]
    """
    kappa_dim = np.array([1, 2, -3, -1])
    basis = np.array(find_orthogonal_basis(kappa_dim), dtype=np.float64)  # (3, 4)
    logger.info(f"正交基矩阵 B: shape={basis}")
    return basis


def sample_etas_for_sample(
    q0: np.ndarray,
    S: np.ndarray,
    B: np.ndarray,
    bounds: Dict[str, Tuple[float, float]],
    channel_names: List[str],
    cfg: dict,
    K: int
) -> np.ndarray:
    """
    为单个样本采样 K 组 eta 系数
    
    采样约束:
    1. 盒约束: -r ≤ η ≤ r
    2. 物理边界: qmin ≤ q ≤ qmax (通过拒绝采样)
    
    Args:
        q0: 原始特征向量，shape (m,)
        S: 量纲矩阵，shape (4, m)
        B: 正交基矩阵，shape (3, 4)
        bounds: 物理边界字典
        channel_names: 通道名称列表
        cfg: 配置字典
        K: 要生成的系数组数
    
    Returns:
        etas: eta 系数矩阵，shape (K, 3)
    """

    # 构建边界向量
    qmin = np.array([bounds[name][0] for name in channel_names], dtype=np.float64)
    qmax = np.array([bounds[name][1] for name in channel_names], dtype=np.float64)
    
    # 构建采样配置
    sampling_cfg = cfg.get('sampling', {})
    sc = SamplingConfig(
        box_range=float(sampling_cfg.get('box_range', 0.2)),
        distribution=str(sampling_cfg.get('method', 'uniform')),
        trunc_norm_std=float(sampling_cfg.get('trunc_norm_std', 0.1)),
        max_trials=int(sampling_cfg.get('max_trials', 10)),
        oversample_factor=int(sampling_cfg.get('oversample_factor', 3)),
        seed=sampling_cfg.get('seed', None)
    )
    
    # 调用统一的采样函数
    etas = _sample_etas(S, q0, qmin, qmax, B, sc, K)
    return etas

# ============================================================================
# 主流程
# ============================================================================

def generate_alphas(
    input_h5_path: str,
    output_alpha_path: str,
    config_path: str,
    n_coefficients: int
) -> None:
    """
    为数据集中的每个样本生成增强系数（alpha向量）
    
    Args:
        input_h5_path: 输入 H5 文件路径
        output_alpha_path: 输出 alpha.npy 文件路径
        config_path: 配置文件路径
        n_coefficients: 每个样本要生成的系数组数（K）
    """
    logger.info("="*60)
    logger.info("Buckingham π 增强参数生成")
    logger.info("="*60)
    
    # 1. 加载配置
    logger.info(f"\n[1/5] 加载配置文件: {config_path}")
    cfg = load_config(config_path)
    
    # 2. 构建量纲矩阵和正交基
    logger.info("\n[2/5] 构建量纲矩阵和正交基")
    channel_names = list(cfg['channel_mapping'].keys())
    dim_exponents_dict = cfg['dim_exponents']
    S, channel_names = build_dimensional_matrix(channel_names, dim_exponents_dict)
    B = compute_orthogonal_basis()
    
    # 3. 打开输入文件
    logger.info(f"\n[3/5] 读取输入文件: {input_h5_path}")
    with h5py.File(input_h5_path, 'r') as h5_in:
        N = h5_in['inputs'].shape[0]
        logger.info(f"样本数: {N}")
        logger.info(f"每样本生成系数组数: {n_coefficients}")
        
        # 4. 为每个样本生成 alpha
        logger.info(f"\n[4/5] 生成增强参数")
        alphas = np.zeros((N, n_coefficients, 4), dtype=np.float32)
        inputs = h5_in['inputs']
        q0s = extract_q0_all(inputs, cfg)
        
        with tqdm(total=N, desc="生成进度") as pbar:
            for i in range(N):
                # 提取 q0
                q0 = q0s[i]
                # 采样 eta
                etas = sample_etas_for_sample(
                    q0, S, B,
                    cfg['bounds'], channel_names, cfg,
                    n_coefficients
                )
                
                # 转换为 alpha: alpha = eta @ B
                alpha = etas @ B  # (K, 3) @ (3, 4) -> (K, 4)
                alphas[i] = alpha.astype(np.float32)
                
                pbar.update(1)
                
                # 定期输出日志
                if (i + 1) % 50 == 0 or i == N - 1:
                    logger.info(f"已完成 {i+1}/{N} 个样本")
    
    # 5. 保存 alpha
    logger.info(f"\n[5/5] 保存增强参数: {output_alpha_path}")
    np.save(output_alpha_path, alphas)
    logger.info(f"Alpha 形状: {alphas.shape}")
    logger.info("="*60)


def main():
    parser = argparse.ArgumentParser(description="Buckingham π 增强参数生成", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', '-i', type=str, required=True)
    parser.add_argument('--output', '-o', type=str, required=True)
    parser.add_argument('--config', '-c', type=str, required=True)
    parser.add_argument('--n_coefficients', '-n', type=int, required=True)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)
        logger.info(f"设置随机种子: {args.seed}")
    if not Path(args.input).exists():
        logger.error(f"输入文件不存在: {args.input}")
        sys.exit(1)
    if not Path(args.config).exists():
        logger.error(f"配置文件不存在: {args.config}")
        sys.exit(1)
    if Path(args.output).exists():
        logger.warning(f"输出文件已存在，将被覆盖: {args.output}")
    # 生成参数
    try:
        generate_alphas(
            args.input,
            args.output,
            args.config,
            args.n_coefficients
        )
    except Exception as e:
        logger.error(f"生成过程出错: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
