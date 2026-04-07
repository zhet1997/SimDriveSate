"""
分析可视化模块

提供t-SNE和数据集分析相关的可视化功能
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import logging

logger = logging.getLogger(__name__)

# 禁止matplotlib的DEBUG日志，避免大量字体查找信息
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
logging.getLogger('PIL').setLevel(logging.WARNING)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_tsne_comparison(
    features_tsne: np.ndarray,
    labels: np.ndarray,
    save_path: Optional[Path] = None,
    title: str = "t-SNE Dataset Comparison",
    dataset_names: Optional[Dict[str, str]] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> None:
    """
    绘制t-SNE对比散点图
    
    Args:
        features_tsne: t-SNE降维后的特征 shape (N, 2)
        labels: 数据集标签
        save_path: 保存路径，None则显示
        title: 图标题
        dataset_names: 数据集名称映射 {'dataset1': '显示名称'}
        figsize: 图像大小
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # 默认数据集名称映射
    if dataset_names is None:
        dataset_names = {
            'dataset1': 'Dataset 1',
            'dataset2': 'Dataset 2'
        }
    
    # 数据集颜色映射
    dataset_colors = {
        'dataset1': '#1f77b4',  # 蓝色
        'dataset2': '#ff7f0e'   # 橙色
    }
    
    # 按数据集绘制散点
    unique_labels = np.unique(labels)
    for label in unique_labels:
        mask = labels == label
        ax.scatter(
            features_tsne[mask, 0],
            features_tsne[mask, 1],
            color=dataset_colors.get(label, '#888888'),
            label=dataset_names.get(label, label),
            alpha=0.7,
            s=40,
            edgecolors='k',
            linewidth=0.3
        )
    
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=14)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14)
    ax.legend(title="Dataset", loc='upper right', fontsize=12, title_fontsize=14)
    ax.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        logger.info(f"t-SNE对比图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_dataset_distribution(
    features: np.ndarray,
    labels: np.ndarray,
    save_path: Optional[Path] = None,
    feature_names: Optional[List[str]] = None,
    n_features: int = 6
) -> None:
    """
    绘制数据集特征分布对比图
    
    Args:
        features: 原始特征矩阵 shape (N, D)
        labels: 数据集标签
        save_path: 保存路径
        feature_names: 特征名称列表
        n_features: 显示前n个特征的分布
    """
    unique_labels = np.unique(labels)
    n_cols = min(n_features, features.shape[1])
    n_rows = (n_cols + 2) // 3
    
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]
    
    for i in range(n_cols):
        ax = axes[i]
        
        for label in unique_labels:
            mask = labels == label
            ax.hist(
                features[mask, i],
                bins=50,
                alpha=0.6,
                label=label,
                density=True
            )
        
        feature_name = feature_names[i] if feature_names else f"Feature {i}"
        ax.set_xlabel(feature_name)
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(alpha=0.3)
    
    # 隐藏多余的子图
    for i in range(n_cols, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Feature Distribution Comparison', fontsize=16, y=0.995)
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"特征分布图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def save_tsne_statistics(
    result: Dict,
    save_path: Path
) -> None:
    """
    保存t-SNE分析统计信息为CSV
    
    Args:
        result: compare_datasets_tsne返回的结果字典
        save_path: CSV保存路径
    """
    df = pd.DataFrame({
        'sample_id': result['sample_ids'],
        'dataset': result['labels'],
        'tsne_dim1': result['features_tsne'][:, 0],
        'tsne_dim2': result['features_tsne'][:, 1]
    })
    
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    logger.info(f"统计信息已保存: {save_path}")


def plot_feature_histogram(
    features: np.ndarray,
    save_path: Optional[Path] = None,
    bins: int = 100,
    title: str = "Feature Value Distribution"
) -> None:
    """
    绘制特征值分布直方图
    
    Args:
        features: 特征矩阵
        save_path: 保存路径
        bins: 直方图bins数量
        title: 图标题
    """
    plt.figure(figsize=(12, 6))
    
    # 展平所有特征
    feature_values = features.flatten()
    
    plt.hist(feature_values, bins=bins, alpha=0.7, edgecolor='black')
    plt.xlabel('Feature Value')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.grid(alpha=0.3)
    
    # 添加统计信息
    stats_text = f'Mean: {np.mean(feature_values):.2f}\n'
    stats_text += f'Std: {np.std(feature_values):.2f}\n'
    stats_text += f'Min: {np.min(feature_values):.2f}\n'
    stats_text += f'Max: {np.max(feature_values):.2f}'
    
    plt.text(
        0.98, 0.97, stats_text,
        transform=plt.gca().transAxes,
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        fontsize=10
    )
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"特征直方图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_sample_count_comparison(
    result: Dict,
    save_path: Optional[Path] = None
) -> None:
    """
    绘制数据集样本数量对比图
    
    Args:
        result: compare_datasets_tsne返回的结果字典
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    datasets = ['Dataset 1', 'Dataset 2']
    counts = [result['dataset1_count'], result['dataset2_count']]
    colors = ['#1f77b4', '#ff7f0e']
    
    bars = ax.bar(datasets, counts, color=colors, alpha=0.7, edgecolor='black')
    
    # 在柱子上添加数值标签
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f'{count}',
            ha='center',
            va='bottom',
            fontsize=12,
            fontweight='bold'
        )
    
    ax.set_ylabel('Sample Count', fontsize=12)
    ax.set_title('Dataset Sample Count Comparison', fontsize=14, pad=15)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"样本数量对比图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()

