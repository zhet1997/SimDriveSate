import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import json
import pandas as pd

# 可视化一个数据集的tsne
def load_dataset(dataset_root, feature_name="heat_source"):
    """加载数据集的特征和标签"""
    features = []
    labels = []
    sample_ids = []

    # 获取所有样本文件夹并排序
    sample_dirs = [d for d in os.listdir(dataset_root)
                   if d.startswith("sample_") and os.path.isdir(os.path.join(dataset_root, d))]
    sample_dirs.sort()  # 按样本编号排序

    total_samples = len(sample_dirs)
    print(f"发现 {total_samples} 个样本，开始加载...")

    for i, sample_dir in enumerate(sample_dirs, 1):
        sample_path = os.path.join(dataset_root, sample_dir)

        # 显示进度
        if i % 50 == 0 or i == total_samples:
            print(f"已加载 {i}/{total_samples} 个样本")

        # 1. 读取标签（元件个数）
        info_path = os.path.join(sample_path, "sample_info.json")
        if not os.path.exists(info_path):
            print(f"警告：{sample_dir} 缺少 sample_info.json，已跳过")
            continue

        try:
            with open(info_path, "r", encoding="utf-8") as f:
                sample_info = json.load(f)
            component_num = sample_info["component_count"]
        except Exception as e:
            print(f"警告：读取 {sample_dir} 的信息失败: {str(e)}，已跳过")
            continue

        # 2. 读取特征文件并展平（256x256 -> 65536维）
        feature_path = os.path.join(sample_path, f"{feature_name}.npy")
        if not os.path.exists(feature_path):
            print(f"警告：{sample_dir} 缺少 {feature_name}.npy，已跳过")
            continue

        try:
            feature = np.load(feature_path)
            # 确保特征是256x256
            if feature.shape != (256, 256):
                print(f"警告：{sample_dir} 的特征不是256x256，已跳过")
                continue
            feature_flat = feature.flatten()  # 展平为一维向量
        except Exception as e:
            print(f"警告：读取 {sample_dir} 的特征失败: {str(e)}，已跳过")
            continue

        # 添加到列表
        features.append(feature_flat)
        labels.append(component_num)
        sample_ids.append(sample_dir)

    # 转换为numpy数组
    features = np.array(features)
    labels = np.array(labels)

    print(f"加载完成！有效样本数: {len(features)}")
    return features, labels, sample_ids


def tsne_visualization(features, labels, sample_ids, output_dir,
                       feature_name="heat_source", perplexity=30,
                       use_pca_preprocessing=True, pca_components=50):
    """执行t-SNE降维并可视化结果（优化版）"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 1. 可选：使用PCA预降维（处理高维数据时加速t-SNE）
    if use_pca_preprocessing and features.shape[1] > pca_components:
        print(f"使用PCA预降维：{features.shape[1]}维 -> {pca_components}维")
        pca = PCA(n_components=pca_components, random_state=42)
        features_reduced = pca.fit_transform(features)
        print(f"PCA解释方差比例：{np.sum(pca.explained_variance_ratio_):.4f}")
    else:
        features_reduced = features

    # 2. 执行t-SNE降维
    print(f"开始t-SNE降维（perplexity={perplexity}）...")
    tsne = TSNE(
        n_components=2,  # 降维到2D
        perplexity=perplexity,  # 控制局部与全局结构的平衡
        random_state=42,  # 固定随机种子，确保结果可复现
        verbose=1  # 显示进度
    )
    features_tsne = tsne.fit_transform(features_reduced)
    print(f"t-SNE降维完成，形状：{features_tsne.shape}")

    # 3. 准备可视化
    unique_labels = np.unique(labels)
    num_labels = len(unique_labels)

    # 创建颜色映射（使用离散色卡，增强类别区分度）
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0, 1, num_labels))
    label_color_map = {label: colors[i] for i, label in enumerate(unique_labels)}

    # 4. 绘制t-SNE散点图（优化显示效果）
    plt.figure(figsize=(14, 10))  # 增大画布

    # 获取当前坐标轴对象
    ax = plt.gca()

    for label in unique_labels:
        mask = labels == label
        ax.scatter(
            features_tsne[mask, 0],
            features_tsne[mask, 1],
            color=label_color_map[label],
            label=f"{label} components",
            alpha=0.6,  # 降低透明度，减少重叠遮挡
            s=30,  # 减小点大小，避免拥挤
            edgecolors='k',  # 黑色边缘，增强点的轮廓
            linewidth=0.3,  # 边缘线宽度
            marker='o'
        )

    # 添加标题和标签（英文）
    ax.set_title(f'{feature_name} feature t-SNE visualization (256x256)\nPerplexity={perplexity}',
                 fontsize=16, pad=20)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=14)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14)

    # 优化图例：底部水平排列，避免遮挡
    ax.legend(
        title="Component Count",
        bbox_to_anchor=(0.5, -0.12),  # 底部居中
        loc='lower center',
        ncol=min(5, num_labels),  # 根据类别数量调整列数
        fontsize=10,
        title_fontsize=12
    )

    # 优化颜色条：显式刻度对应元件个数
    sm = plt.cm.ScalarMappable(cmap=cmap)
    sm.set_array(unique_labels)
    cbar = plt.colorbar(
        sm,
        ax=ax,
        label='Component Count',
        ticks=unique_labels,  # 刻度与元件个数对应
        # pad=0.15  # 增大与主图的间距
    )
    cbar.ax.tick_params(labelsize=10)

    # 调整布局，确保所有元素可见
    plt.tight_layout()

    # 保存图片（高分辨率）
    img_path = os.path.join(output_dir, f'{feature_name}_tsne_perplexity_{perplexity}.png')
    plt.savefig(img_path, dpi=600, bbox_inches='tight')  # 提高分辨率到600dpi
    print(f"t-SNE可视化结果已保存至：{img_path}")

    # 5. 保存统计信息
    stats = pd.Series(labels).value_counts().sort_index()
    stats_path = os.path.join(output_dir, f'{feature_name}_component_count_stats.csv')
    stats.to_csv(stats_path)
    print(f"元件数量统计已保存至：{stats_path}")

    # 6. 保存t-SNE坐标（可选，用于后续分析）
    tsne_df = pd.DataFrame({
        'sample_id': sample_ids,
        'tsne_1': features_tsne[:, 0],
        'tsne_2': features_tsne[:, 1],
        'component_count': labels
    })
    tsne_coords_path = os.path.join(output_dir, f'{feature_name}_tsne_coordinates.csv')
    tsne_df.to_csv(tsne_coords_path, index=False)
    print(f"t-SNE坐标已保存至：{tsne_coords_path}")

    return features_tsne


def main():
    # 配置参数（请根据你的实际情况修改）
    config = {
        "dataset_root": "./heat_dataset_new_new",  # 数据集根目录
        "feature_name": "temperature",  # 要可视化的特征
        "output_dir": "./enhanced_visualization_results",  # 结果保存目录
        "perplexity_values": [70],  # 尝试多个perplexity值
        "use_pca_preprocessing": True,
        "pca_components": 50
    }

    print("=== 增强版数据集t-SNE可视化工具 ===")
    print(f"数据集路径: {config['dataset_root']}")
    print(f"特征名称: {config['feature_name']}")
    print(f"结果保存路径: {config['output_dir']}")
    print(f"尝试的perplexity值: {config['perplexity_values']}")

    # 1. 加载数据
    features, labels, sample_ids = load_dataset(
        dataset_root=config["dataset_root"],
        feature_name=config["feature_name"]
    )

    if len(features) == 0:
        print("错误：未加载到任何有效样本，请检查数据集路径和文件完整性")
        return

    # 2. 对每个perplexity值执行t-SNE可视化
    for perplexity in config["perplexity_values"]:
        print(f"\n----- 开始处理perplexity={perplexity} -----")
        tsne_visualization(
            features=features,
            labels=labels,
            sample_ids=sample_ids,
            output_dir=config["output_dir"],
            feature_name=config["feature_name"],
            perplexity=perplexity,
            use_pca_preprocessing=config["use_pca_preprocessing"],
            pca_components=config["pca_components"]
        )

    print("\n=== 所有操作完成 ===")


if __name__ == "__main__":
    main()
