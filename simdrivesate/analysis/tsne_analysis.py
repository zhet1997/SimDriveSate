"""
t-SNE数据集分析模块

提供基于t-SNE的数据集降维和可视化分析功能
"""

import os
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import logging

logger = logging.getLogger(__name__)


def load_dataset_features(
    dataset_root: Path,
    feature_name: str = "temperature",
    dataset_label: str = "dataset"
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    加载数据集的特征数据
    
    Args:
        dataset_root: 数据集根目录
        feature_name: 特征文件名（默认temperature.npy）
        dataset_label: 数据集标识符
    
    Returns:
        Tuple[np.ndarray, np.ndarray, List[str]]: (特征矩阵, 标签数组, 样本ID列表)
            - features: shape (N, D) 展平后的特征
            - labels: shape (N,) 数据集标签
            - sample_ids: List[str] 样本ID列表
    
    Notes:
        - 自动展平256x256特征为65536维向量
        - 跳过缺失或异常的样本
    """
    dataset_root = Path(dataset_root)
    features = []
    labels = []
    sample_ids = []
    
    # 获取所有样本目录
    sample_dirs = sorted([
        d for d in dataset_root.iterdir()
        if d.is_dir() and d.name.startswith("sample_")
    ])
    
    total_samples = len(sample_dirs)
    logger.info(f"加载数据集 {dataset_label}，共 {total_samples} 个样本")
    
    for i, sample_dir in enumerate(sample_dirs, 1):
        # 显示进度
        if i % 50 == 0 or i == total_samples:
            logger.info(f"  {dataset_label}: 已加载 {i}/{total_samples} 个样本")
        
        # 检查sample_info.json
        info_path = sample_dir / "sample_info.json"
        if not info_path.exists():
            logger.warning(f"样本 {sample_dir.name} 缺少 sample_info.json，跳过")
            continue
        
        # 加载特征文件
        feature_path = sample_dir / f"{feature_name}.npy"
        if not feature_path.exists():
            logger.warning(f"样本 {sample_dir.name} 缺少 {feature_name}.npy，跳过")
            continue
        
        try:
            feature = np.load(feature_path)
            
            # 验证形状
            if feature.shape != (256, 256):
                logger.warning(f"样本 {sample_dir.name} 特征形状错误: {feature.shape}，跳过")
                continue
            
            # 展平特征
            feature_flat = feature.flatten()
            
            features.append(feature_flat)
            labels.append(dataset_label)
            sample_ids.append(f"{dataset_label}_{sample_dir.name}")
            
        except Exception as e:
            logger.warning(f"读取样本 {sample_dir.name} 失败: {str(e)}，跳过")
            continue
    
    # 转换为numpy数组
    features = np.array(features)
    labels = np.array(labels)
    
    logger.info(f"{dataset_label} 加载完成: {len(features)} 个有效样本")
    
    return features, labels, sample_ids


def apply_pca_preprocessing(
    features: np.ndarray,
    n_components: int = 50,
    random_state: int = 42
) -> Tuple[np.ndarray, float]:
    """
    使用PCA进行预降维
    
    Args:
        features: 输入特征矩阵 shape (N, D)
        n_components: 降维后的维度
        random_state: 随机种子
    
    Returns:
        Tuple[np.ndarray, float]: (降维后特征, 解释方差比例)
    """
    if features.shape[1] <= n_components:
        logger.info(f"特征维度 {features.shape[1]} <= {n_components}，跳过PCA")
        return features, 1.0
    
    logger.info(f"应用PCA预降维: {features.shape[1]}维 -> {n_components}维")
    
    pca = PCA(n_components=n_components, random_state=random_state)
    features_reduced = pca.fit_transform(features)
    explained_variance = np.sum(pca.explained_variance_ratio_)
    
    logger.info(f"PCA解释方差比例: {explained_variance:.4f}")
    
    return features_reduced, explained_variance


def compute_tsne(
    features: np.ndarray,
    perplexity: int = 30,
    random_state: int = 42,
    n_components: int = 2,
    verbose: int = 1
) -> np.ndarray:
    """
    计算t-SNE降维
    
    Args:
        features: 输入特征矩阵 shape (N, D)
        perplexity: t-SNE困惑度参数
        random_state: 随机种子
        n_components: 降维目标维度（默认2D）
        verbose: 详细程度
    
    Returns:
        np.ndarray: 降维后的特征 shape (N, n_components)
    """
    logger.info(f"开始t-SNE降维 (perplexity={perplexity})")
    
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        verbose=verbose
    )
    
    features_tsne = tsne.fit_transform(features)
    
    logger.info(f"t-SNE降维完成: {features_tsne.shape}")
    
    return features_tsne


def compare_datasets_tsne(
    dataset1_root: Path,
    dataset2_root: Path,
    feature_name: str = "temperature",
    perplexity: int = 30,
    use_pca: bool = True,
    pca_components: int = 50
) -> Dict:
    """
    对比两个数据集的t-SNE分析
    
    Args:
        dataset1_root: 第一个数据集路径
        dataset2_root: 第二个数据集路径
        feature_name: 特征名称
        perplexity: t-SNE困惑度
        use_pca: 是否使用PCA预降维
        pca_components: PCA目标维度
    
    Returns:
        Dict: 包含t-SNE结果和统计信息的字典
            - features_tsne: t-SNE降维结果
            - labels: 数据集标签
            - sample_ids: 样本ID列表
            - dataset1_count: 数据集1样本数
            - dataset2_count: 数据集2样本数
            - pca_variance: PCA解释方差（如果使用）
    """
    # 加载两个数据集
    feat1, lbl1, id1 = load_dataset_features(
        dataset1_root, feature_name, "dataset1"
    )
    feat2, lbl2, id2 = load_dataset_features(
        dataset2_root, feature_name, "dataset2"
    )
    
    # 检查有效样本
    if len(feat1) == 0 and len(feat2) == 0:
        raise ValueError("两个数据集均未加载到有效样本")
    
    if len(feat1) == 0:
        logger.warning("数据集1无有效样本，仅分析数据集2")
        features = feat2
        labels = lbl2
        sample_ids = id2
    elif len(feat2) == 0:
        logger.warning("数据集2无有效样本，仅分析数据集1")
        features = feat1
        labels = lbl1
        sample_ids = id1
    else:
        # 合并数据集
        features = np.vstack((feat1, feat2))
        labels = np.hstack((lbl1, lbl2))
        sample_ids = id1 + id2
    
    logger.info(f"合并后总样本数: {len(features)}, 特征维度: {features.shape[1]}")
    
    # PCA预降维
    pca_variance = None
    if use_pca:
        features, pca_variance = apply_pca_preprocessing(
            features, n_components=pca_components
        )
    
    # t-SNE降维
    features_tsne = compute_tsne(features, perplexity=perplexity)
    
    # 返回结果
    result = {
        'features_tsne': features_tsne,
        'labels': labels,
        'sample_ids': sample_ids,
        'dataset1_count': len(feat1),
        'dataset2_count': len(feat2),
        'perplexity': perplexity,
        'pca_variance': pca_variance
    }
    
    return result


def analyze_feature_distribution(
    features: np.ndarray,
    labels: np.ndarray
) -> Dict:
    """
    分析特征分布统计信息
    
    Args:
        features: 特征矩阵
        labels: 标签数组
    
    Returns:
        Dict: 统计信息
    """
    unique_labels = np.unique(labels)
    stats = {}
    
    for label in unique_labels:
        mask = labels == label
        label_features = features[mask]
        
        stats[label] = {
            'count': len(label_features),
            'mean': np.mean(label_features, axis=0),
            'std': np.std(label_features, axis=0),
            'min': np.min(label_features, axis=0),
            'max': np.max(label_features, axis=0)
        }
    
    return stats


