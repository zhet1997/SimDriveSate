import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import json
import pandas as pd

# 可视化两个数据集的tsne
def load_single_dataset(dataset_root, feature_name="temperature", dataset_label="dataset1"):
    """
    加载单个数据集的特征，并添加数据集标识
    :param dataset_root: 单个数据集根目录
    :param feature_name: 特征名称（这里固定为temperature）
    :param dataset_label: 数据集标识（如"dataset1"/"dataset2"）
    :return: 展平的特征、数据集标识标签、样本ID
    """
    features = []
    dataset_labels = []  # 标记每个样本属于哪个数据集
    sample_ids = []

    # 获取所有样本文件夹并排序
    sample_dirs = [d for d in os.listdir(dataset_root)
                   if d.startswith("sample_") and os.path.isdir(os.path.join(dataset_root, d))]
    sample_dirs.sort()

    total_samples = len(sample_dirs)
    print(f"正在加载 {dataset_label}（路径：{dataset_root}），共发现 {total_samples} 个样本")

    for i, sample_dir in enumerate(sample_dirs, 1):
        sample_path = os.path.join(dataset_root, sample_dir)

        # 显示进度
        if i % 50 == 0 or i == total_samples:
            print(f"  {dataset_label}：已加载 {i}/{total_samples} 个样本")

        # 1. 读取sample_info.json（仅验证存在，无需元件个数）
        info_path = os.path.join(sample_path, "sample_info.json")
        if not os.path.exists(info_path):
            print(f"  警告：{sample_dir} 缺少 sample_info.json，已跳过")
            continue

        # 2. 读取温度场特征并展平（256x256 → 65536维）
        feature_path = os.path.join(sample_path, f"{feature_name}.npy")
        if not os.path.exists(feature_path):
            print(f"  警告：{sample_dir} 缺少 {feature_name}.npy，已跳过")
            continue

        try:
            feature = np.load(feature_path)
            # 确保特征是256x256（避免异常尺寸）
            if feature.shape != (256, 256):
                print(f"  警告：{sample_dir} 的特征不是256x256，已跳过")
                continue
            feature_flat = feature.flatten()
        except Exception as e:
            print(f"  警告：读取 {sample_dir} 的特征失败: {str(e)}，已跳过")
            continue

        # 添加到列表
        features.append(feature_flat)
        dataset_labels.append(dataset_label)  # 标记数据集归属
        sample_ids.append(f"{dataset_label}_{sample_dir}")  # 样本ID加数据集前缀，避免重复

    # 转换为numpy数组
    features = np.array(features)
    dataset_labels = np.array(dataset_labels)

    print(f"{dataset_label} 加载完成！有效样本数: {len(features)}\n")
    return features, dataset_labels, sample_ids


def two_datasets_tsne_comparison(dataset1_root, dataset2_root, output_dir,
                                 feature_name="temperature", perplexity=30,
                                 use_pca_preprocessing=True, pca_components=50):
    """
    对比两个数据集的t-SNE可视化（按数据集着色）
    :param dataset1_root: 第一个数据集根目录（heat_dataset_new_new）
    :param dataset2_root: 第二个数据集根目录（heat_dataset_new_0917）
    :param output_dir: 结果保存目录
    """
    # 1. 分别加载两个数据集
    feat1, lbl1, id1 = load_single_dataset(dataset1_root, feature_name, dataset_label="dataset1")
    feat2, lbl2, id2 = load_single_dataset(dataset2_root, feature_name, dataset_label="dataset2")

    # 检查是否有有效样本
    if len(feat1) == 0 and len(feat2) == 0:
        print("错误：两个数据集均未加载到有效样本！")
        return
    elif len(feat1) == 0:
        print("警告：第一个数据集未加载到有效样本，仅显示第二个数据集")
        features = feat2
        dataset_labels = lbl2
        sample_ids = id2
    elif len(feat2) == 0:
        print("警告：第二个数据集未加载到有效样本，仅显示第一个数据集")
        features = feat1
        dataset_labels = lbl1
        sample_ids = id1
    else:
        # 2. 合并两个数据集的特征和标签
        features = np.vstack((feat1, feat2))  # 合并特征（垂直堆叠）
        dataset_labels = np.hstack((lbl1, lbl2))  # 合并数据集标签（水平堆叠）
        sample_ids = id1 + id2  # 合并样本ID

    print(f"合并后总样本数：{len(features)}，总特征维度：{features.shape[1]}")

    # 3. PCA预降维（加速t-SNE）
    if use_pca_preprocessing and features.shape[1] > pca_components:
        print(f"使用PCA预降维：{features.shape[1]}维 -> {pca_components}维")
        pca = PCA(n_components=pca_components, random_state=42)
        features_reduced = pca.fit_transform(features)
        print(f"PCA解释方差比例：{np.sum(pca.explained_variance_ratio_):.4f}")
    else:
        features_reduced = features

    # 4. t-SNE降维
    print(f"开始t-SNE降维（perplexity={perplexity}）...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
        verbose=1
    )
    features_tsne = tsne.fit_transform(features_reduced)
    print(f"t-SNE降维完成，降维后形状：{features_tsne.shape}")

    # 5. 可视化配置（仅用两种颜色区分数据集）
    plt.figure(figsize=(14, 10))
    ax = plt.gca()

    # 定义数据集-颜色映射（对比明显的两种颜色）
    dataset_color_map = {
        "dataset1": "#1f77b4",  # 蓝色（第一个数据集：heat_dataset_new_new）
        "dataset2": "#ff7f0e"   # 橙色（第二个数据集：heat_dataset_new_0917）
    }
    # 数据集名称映射（更易读）
    dataset_name_map = {
        "dataset1": "heat_dataset_new_new",
        "dataset2": "heat_0922"
    }

    # 按数据集绘制散点
    unique_datasets = np.unique(dataset_labels)
    for dataset in unique_datasets:
        mask = dataset_labels == dataset
        ax.scatter(
            features_tsne[mask, 0],
            features_tsne[mask, 1],
            color=dataset_color_map.get(dataset, "#888888"),  # 未知数据集用灰色
            label=dataset_name_map.get(dataset, dataset),  # 显示数据集全称
            alpha=0.7,  # 透明度适中，避免重叠遮挡
            s=40,       # 点大小适中
            edgecolors='k',
            linewidth=0.3
        )

    # 6. 图表装饰（突出对比目的）
    ax.set_title(
        f'Temperature Field t-SNE Comparison (Two Datasets)\nPerplexity={perplexity}',
        fontsize=16, pad=20
    )
    ax.set_xlabel('t-SNE Dimension 1', fontsize=14)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14)

    # 图例（放在右上角，避免遮挡）
    ax.legend(
        title="Dataset",
        loc='upper right',
        fontsize=12,
        title_fontsize=14
    )

    # 网格线（辅助观察分布范围）
    ax.grid(alpha=0.3, linestyle='--')

    # 7. 保存结果
    os.makedirs(output_dir, exist_ok=True)

    # 保存t-SNE图（高分辨率）
    img_path = os.path.join(output_dir, f'two_datasets_tsne_perplexity_{perplexity}.png')
    plt.tight_layout()
    plt.savefig(img_path, dpi=600, bbox_inches='tight')
    print(f"\n t-SNE对比图已保存至：{img_path}")

    # 保存样本统计信息
    stats_df = pd.DataFrame({
        "sample_id": sample_ids,
        "dataset": dataset_labels,
        "tsne_dim1": features_tsne[:, 0],
        "tsne_dim2": features_tsne[:, 1]
    })
    stats_path = os.path.join(output_dir, "two_datasets_tsne_stats.csv")
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(f"样本统计信息已保存至：{stats_path}")

    return features_tsne, stats_df


def main():
    # 配置参数（请根据你的实际路径修改！）
    config = {
        "dataset1_root": "./heat_dataset_new_0917",  # 第一个数据集（你的原数据集）
        "dataset2_root": "./heat_dataset_0918", # 第二个数据集（待对比的数据集）
        "output_dir": "./two_tsne_comparison",  # 结果保存目录
        "perplexity_values": [30, 50],  # 尝试多个perplexity值（推荐30/50）
        "use_pca_preprocessing": True,
        "pca_components": 50
    }

    print("=== 两个数据集温度场t-SNE对比工具 ===\n")
    print(f"数据集1路径: {config['dataset1_root']}")
    print(f"数据集2路径: {config['dataset2_root']}")
    print(f"结果保存路径: {config['output_dir']}")
    print(f"尝试的perplexity值: {config['perplexity_values']}\n")

    # 对每个perplexity值执行对比（不同perplexity可能影响包含关系判断）
    for perplexity in config["perplexity_values"]:
        print("=" * 60)
        print(f"开始处理 perplexity={perplexity}")
        print("=" * 60)
        two_datasets_tsne_comparison(
            dataset1_root=config["dataset1_root"],
            dataset2_root=config["dataset2_root"],
            output_dir=config["output_dir"],
            perplexity=perplexity,
            use_pca_preprocessing=config["use_pca_preprocessing"],
            pca_components=config["pca_components"]
        )

    print("\n=== 所有对比任务完成 ===")


if __name__ == "__main__":
    main()
# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.manifold import TSNE
# from sklearn.decomposition import PCA
# import json
# import pandas as pd
#
#
# def load_single_dataset(dataset_root, feature_name="temperature", dataset_label="dataset1"):
#     """加载数据集，新增“元件数量分组”（低/高）"""
#     features = []
#     dataset_labels = []  # 数据集标识
#     component_counts = []  # 元件个数
#     groups = []  # 低/高数量组（10-15为low，16-20为high）
#     sample_ids = []
#
#     sample_dirs = [d for d in os.listdir(dataset_root)
#                    if d.startswith("sample_") and os.path.isdir(os.path.join(dataset_root, d))]
#     sample_dirs.sort()
#
#     total_samples = len(sample_dirs)
#     print(f"正在加载 {dataset_label}（路径：{dataset_root}），共发现 {total_samples} 个样本")
#
#     # 定义数量分组范围
#     low_count_range = (10, 15)   # 低数量区间
#     high_count_range = (16, 20)  # 高数量区间
#
#     for i, sample_dir in enumerate(sample_dirs, 1):
#         sample_path = os.path.join(dataset_root, sample_dir)
#
#         if i % 50 == 0 or i == total_samples:
#             print(f"  {dataset_label}：已加载 {i}/{total_samples} 个样本")
#
#         # 1. 读取sample_info.json获取元件个数
#         info_path = os.path.join(sample_path, "sample_info.json")
#         if not os.path.exists(info_path):
#             print(f"  警告：{sample_dir} 缺少 sample_info.json，已跳过")
#             continue
#
#         try:
#             with open(info_path, "r", encoding="utf-8") as f:
#                 sample_info = json.load(f)
#             component_count = sample_info["component_count"]
#         except Exception as e:
#             print(f"  警告：{sample_dir} 读取元件个数失败: {str(e)}，已跳过")
#             continue
#
#         # 2. 读取温度场特征并展平
#         feature_path = os.path.join(sample_path, f"{feature_name}.npy")
#         if not os.path.exists(feature_path):
#             print(f"  警告：{sample_dir} 缺少 {feature_name}.npy，已跳过")
#             continue
#
#         try:
#             feature = np.load(feature_path)
#             if feature.shape != (256, 256):
#                 print(f"  警告：{sample_dir} 的特征不是256x256，已跳过")
#                 continue
#             feature_flat = feature.flatten()
#         except Exception as e:
#             print(f"  警告：读取 {sample_dir} 的特征失败: {str(e)}，已跳过")
#             continue
#
#         # 3. 判断元件数量属于“低组”还是“高组”
#         if low_count_range[0] <= component_count <= low_count_range[1]:
#             group = "low"
#         elif high_count_range[0] <= component_count <= high_count_range[1]:
#             group = "high"
#         else:
#             group = "other"  # 理论无此情况，因元件数范围是10-20
#
#         # 加入列表
#         features.append(feature_flat)
#         dataset_labels.append(dataset_label)
#         component_counts.append(component_count)
#         groups.append(group)
#         sample_ids.append(f"{dataset_label}_{sample_dir}")
#
#     # 转换为numpy数组
#     features = np.array(features)
#     dataset_labels = np.array(dataset_labels)
#     component_counts = np.array(component_counts)
#     groups = np.array(groups)
#
#     print(f"{dataset_label} 加载完成！有效样本数: {len(features)}\n")
#     return features, dataset_labels, component_counts, groups, sample_ids
#
#
# def two_datasets_tsne_comparison(dataset1_root, dataset2_root, output_dir,
#                                  feature_name="temperature", perplexity=30,
#                                  use_pca_preprocessing=True, pca_components=50):
#     """可视化：形状=数据集，颜色=低/高数量组"""
#     # 加载两个数据集（含分组信息）
#     feat1, lbl1, cnt1, grp1, id1 = load_single_dataset(dataset1_root, feature_name, dataset_label="dataset1")
#     feat2, lbl2, cnt2, grp2, id2 = load_single_dataset(dataset2_root, feature_name, dataset_label="dataset2")
#
#     # 处理无有效样本情况
#     if len(feat1) == 0 and len(feat2) == 0:
#         print("错误：两个数据集均未加载到有效样本！")
#         return
#     elif len(feat1) == 0:
#         print("警告：第一个数据集未加载到有效样本，仅显示第二个数据集")
#         features = feat2
#         dataset_labels = lbl2
#         groups = grp2
#         sample_ids = id2
#     elif len(feat2) == 0:
#         print("警告：第二个数据集未加载到有效样本，仅显示第一个数据集")
#         features = feat1
#         dataset_labels = lbl1
#         groups = grp1
#         sample_ids = id1
#     else:
#         # 合并所有数据
#         features = np.vstack((feat1, feat2))
#         dataset_labels = np.hstack((lbl1, lbl2))
#         groups = np.hstack((grp1, grp2))
#         sample_ids = id1 + id2
#
#     print(f"合并后总样本数：{len(features)}，总特征维度：{features.shape[1]}")
#
#     # PCA预降维（加速t-SNE）
#     if use_pca_preprocessing and features.shape[1] > pca_components:
#         print(f"使用PCA预降维：{features.shape[1]}维 -> {pca_components}维")
#         pca = PCA(n_components=pca_components, random_state=42)
#         features_reduced = pca.fit_transform(features)
#         print(f"PCA解释方差比例：{np.sum(pca.explained_variance_ratio_):.4f}")
#     else:
#         features_reduced = features
#
#     # t-SNE降维
#     print(f"开始t-SNE降维（perplexity={perplexity}）...")
#     tsne = TSNE(
#         n_components=2,
#         perplexity=perplexity,
#         random_state=42,
#         verbose=1
#     )
#     features_tsne = tsne.fit_transform(features_reduced)
#     print(f"t-SNE降维完成，降维后形状：{features_tsne.shape}")
#
#     # 可视化配置：形状区分数据集，颜色区分数量组
#     plt.figure(figsize=(16, 12))
#     ax = plt.gca()
#
#     # 映射规则
#     dataset_marker_map = {
#         "dataset1": 'o',    # 圆形 → 数据集1
#         "dataset2": '^'     # 三角形 → 数据集2
#     }
#     group_color_map = {
#         "low": "#1f77b4",   # 蓝色 → 低数量（10-15个元件）
#         "high": "#ff7f0e",  # 橙色 → 高数量（16-20个元件）
#         "other": "#888888"  # 灰色 → 异常值（理论无）
#     }
#     dataset_name_map = {
#         "dataset1": "heat_dataset_new_new",
#         "dataset2": "heat_dataset_new_0918"
#     }
#
#     # 按“数据集+数量组”绘制散点
#     for dataset in np.unique(dataset_labels):
#         dataset_mask = dataset_labels == dataset
#         dataset_marker = dataset_marker_map[dataset]
#         dataset_name = dataset_name_map[dataset]
#
#         for group in ["low", "high"]:
#             group_mask = groups == group
#             combined_mask = dataset_mask & group_mask
#             if np.sum(combined_mask) == 0:
#                 continue  # 无该组合样本，跳过
#
#             ax.scatter(
#                 features_tsne[combined_mask, 0],
#                 features_tsne[combined_mask, 1],
#                 color=group_color_map[group],
#                 marker=dataset_marker,
#                 label=f"{dataset_name} - {group} count",
#                 alpha=0.7,
#                 s=50,
#                 edgecolors='k',
#                 linewidth=0.3
#             )
#
#     # 图表装饰
#     ax.set_title(
#         f'Temperature Field t-SNE Comparison\n(Marker: Dataset, Color: Component Group) | Perplexity={perplexity}',
#         fontsize=16, pad=20
#     )
#     ax.set_xlabel('t-SNE Dimension 1', fontsize=14)
#     ax.set_ylabel('t-SNE Dimension 2', fontsize=14)
#
#     # 图例（底部居中，分2列）
#     ax.legend(
#         title="Dataset & Component Group",
#         bbox_to_anchor=(0.5, -0.15),
#         loc='lower center',
#         ncol=2,
#         fontsize=10,
#         title_fontsize=12
#     )
#
#     ax.grid(alpha=0.3, linestyle='--')
#
#     # 保存结果
#     os.makedirs(output_dir, exist_ok=True)
#     img_path = os.path.join(output_dir, f'two_datasets_tsne_group_perplexity_{perplexity}.png')
#     plt.tight_layout(rect=[0, 0.05, 1, 0.95])
#     plt.savefig(img_path, dpi=600, bbox_inches='tight')
#     print(f"\n t-SNE对比图已保存至：{img_path}")
#
#     # 保存统计信息（含数量组）
#     stats_df = pd.DataFrame({
#         "sample_id": sample_ids,
#         "dataset": dataset_labels,
#         "component_group": groups,
#         "tsne_dim1": features_tsne[:, 0],
#         "tsne_dim2": features_tsne[:, 1]
#     })
#     stats_path = os.path.join(output_dir, "two_datasets_tsne_group_stats.csv")
#     stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
#     print(f"样本统计信息已保存至：{stats_path}")
#
#     return features_tsne, stats_df
#
#
# def main():
#     # 配置参数（请根据实际路径修改）
#     config = {
#         "dataset1_root": "./heat_dataset_new_new",  # 第一个数据集
#         "dataset2_root": "./heat_dataset_new_0918", # 第二个数据集
#         "output_dir": "./two_datasets_tsne_comparison",
#         "perplexity_values": [30, 50],
#         "use_pca_preprocessing": True,
#         "pca_components": 50
#     }
#
#     print("=== 两个数据集t-SNE对比（形状=数据集，颜色=低/高数量组） ===\n")
#     print(f"数据集1路径: {config['dataset1_root']}（形状：圆形'o'）")
#     print(f"数据集2路径: {config['dataset2_root']}（形状：三角形'^'）")
#     print(f"结果保存路径: {config['output_dir']}")
#     print(f"尝试的perplexity值: {config['perplexity_values']}\n")
#
#     # 遍历每个perplexity值
#     for perplexity in config["perplexity_values"]:
#         print("=" * 70)
#         print(f"开始处理 perplexity={perplexity}")
#         print("=" * 70)
#         two_datasets_tsne_comparison(
#             dataset1_root=config["dataset1_root"],
#             dataset2_root=config["dataset2_root"],
#             output_dir=config["output_dir"],
#             perplexity=perplexity,
#             use_pca_preprocessing=config["use_pca_preprocessing"],
#             pca_components=config["pca_components"]
#         )
#
#     print("\n=== 所有对比任务完成 ===")
#
#
# if __name__ == "__main__":
#     main()