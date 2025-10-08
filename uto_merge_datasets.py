# -*- coding: utf-8 -*-
import os
import re
import json
import numpy as np
from tqdm import tqdm  # 进度条库，需提前安装：pip install tqdm


def get_existing_sample_ids(root_dir):
    """扫描并返回所有存在的样本编号（从sample_XXXX文件夹提取）"""
    # 匹配"sample_0001"格式的文件夹，提取数字部分
    sample_pattern = re.compile(r"sample_(\d{4})")
    sample_ids = []

    # 遍历根目录下的所有文件夹
    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):  # 只处理文件夹
            match = sample_pattern.match(item)
            if match:
                try:
                    # 提取4位数字并转换为整数（如"0001"→1）
                    sample_id = int(match.group(1))
                    sample_ids.append(sample_id)
                except ValueError:
                    continue  # 忽略格式错误的文件夹

    # 去重并按编号排序
    sample_ids = sorted(list(set(sample_ids)))
    if sample_ids:
        print(f"检测到有效样本文件夹：共{len(sample_ids)}个，编号范围 {sample_ids[0]}~{sample_ids[-1]}")
    else:
        print("未检测到任何样本文件夹（格式应为sample_XXXX）")
    return sample_ids


def get_merged_ids(total_existing_samples):
    """根据现有总文件的样本数，推测已合并的样本编号（假设按顺序合并）"""
    if total_existing_samples == 0:
        return []
    # 例如：总文件有5个样本 → 已合并编号1~5
    return list(range(1, total_existing_samples + 1))


def merge_single_data_type(root_dir, data_type):
    """合并单个类型的数据（npy/JSON），自动跳过已合并的样本"""
    # 数据类型与总文件名的映射（新增 components 的 JSON 映射）
    type_to_filename = {
        "cooling_mask": "all_cooling_masks.npy",
        "heat_source": "all_heat_sources.npy",
        "sdf": "all_sdfs.npy",
        "temperature": "all_temperatures.npy",
        "heat_source_new.npy": "all_heat_sources_new.npy",
        "components": "all_components.json"  # components 对应 JSON 总文件
    }
    if data_type not in type_to_filename:
        raise ValueError(f"不支持的数据类型：{data_type}，可选类型：{list(type_to_filename.keys())}")

    # 总文件保存路径
    all_samples_dir = os.path.join(root_dir, "all_samples")
    os.makedirs(all_samples_dir, exist_ok=True)
    total_file_path = os.path.join(all_samples_dir, type_to_filename[data_type])

    # 步骤1：获取现有总文件的样本数（区分 npy 和 JSON）
    existing_total = 0
    existing_data = []  # 存储现有数据（npy数组或JSON列表）
    is_json_type = (data_type == "components")  # components 是唯一JSON类型

    if os.path.exists(total_file_path):
        try:
            if is_json_type:
                # 读取JSON文件，列表长度即为样本数
                with open(total_file_path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
                existing_total = len(existing_data) if isinstance(existing_data, list) else 0
                if not isinstance(existing_data, list):
                    raise TypeError(f"JSON总文件根节点必须是列表，实际为{type(existing_data).__name__}")
            else:
                # 读取npy文件，第0维即为样本数
                existing_data = np.load(total_file_path)
                existing_total = existing_data.shape[0] if existing_data.ndim >= 1 else 0
        except Exception as e:
            print(f"警告：现有总文件 {total_file_path} 损坏，将重新创建。错误：{str(e)}")
            existing_data = []  # 损坏则重置为空白

    # 步骤2：确定已合并的样本编号
    merged_ids = get_merged_ids(existing_total)
    if merged_ids:
        print(f"[{data_type}] 现有总文件样本数：{existing_total}，已合并编号：{merged_ids[0]}~{merged_ids[-1]}")
    else:
        print(f"[{data_type}] 未检测到现有总文件，将从新开始合并")

    # 步骤3：扫描所有存在的样本编号
    all_sample_ids = get_existing_sample_ids(root_dir)
    if not all_sample_ids:
        print(f"[{data_type}] 无有效样本文件夹，跳过合并\n")
        return

    # 步骤4：筛选出需要合并的样本（存在但未合并）
    to_merge_ids = [sid for sid in all_sample_ids if sid not in merged_ids]
    if not to_merge_ids:
        print(f"[{data_type}] 所有样本已合并完成，无需操作\n")
        return
    to_merge_ids.sort()  # 按编号排序
    print(f"[{data_type}] 待合并样本数：{len(to_merge_ids)}，编号范围：{to_merge_ids[0]}~{to_merge_ids[-1]}")

    # 步骤5：读取并验证待合并的样本数据
    valid_samples = []
    for sid in tqdm(to_merge_ids, desc=f"正在合并{data_type}"):
        # 单个样本文件路径
        sample_dir = os.path.join(root_dir, f"sample_{sid:04d}")
        if is_json_type:
            data_path = os.path.join(sample_dir, "components.json")  # JSON固定文件名
        else:
            data_path = os.path.join(sample_dir, f"{data_type}.npy")  # npy文件名与类型一致

        # 检查文件是否存在
        if not os.path.exists(data_path):
            print(f"警告：样本 {sid} 的{os.path.basename(data_path)}不存在，路径：{data_path}，已跳过")
            continue

        # 读取并验证数据（区分JSON和npy）
        try:
            if is_json_type:
                # 验证JSON格式：必须是列表，每个元素是字典（含必要字段）
                with open(data_path, "r", encoding="utf-8") as f:
                    comp_data = json.load(f)
                if not isinstance(comp_data, list):
                    raise TypeError(f"components.json根节点必须是列表，实际为{type(comp_data).__name__}")
                # 验证列表内元素（至少包含id和shape字段，避免无效数据）
                for item in comp_data:
                    if not isinstance(item, dict) or "id" not in item or "shape" not in item:
                        raise ValueError(f"components元素缺少id/shape字段，或非字典格式")
                valid_samples.append(comp_data)

            else:
                # 验证npy格式：形状(256,256)，类型匹配
                data = np.load(data_path)
                # 形状验证（固定256x256）
                if data.shape != (256, 256):
                    raise ValueError(f"形状错误（预期(256,256)，实际{data.shape}）")
                # 类型验证（cooling_mask为uint8，其他为float64）
                expected_dtype = np.uint8 if data_type == "cooling_mask" else np.float64
                if data.dtype != expected_dtype:
                    raise TypeError(f"类型错误（预期{expected_dtype}，实际{data.dtype}）")
                valid_samples.append(data)

        except Exception as e:
            print(f"警告：样本 {sid} 读取失败，错误：{str(e)}，已跳过")
            continue

    if not valid_samples:
        print(f"[{data_type}] 无有效样本可合并，跳过\n")
        return

    # 步骤6：合并数据并保存
    if is_json_type:
        # JSON合并：列表拼接
        if existing_data:
            merged_data = existing_data + valid_samples  # 追加新样本
        else:
            merged_data = valid_samples  # 新建列表
        # 保存JSON（保留缩进2，确保可读性）
        with open(total_file_path, "w", encoding="utf-8") as f:
            json.dump(merged_data, f, ensure_ascii=False, indent=2)
    else:
        # npy合并：数组拼接
        new_data = np.stack(valid_samples, axis=0)  # 转为(N,256,256)
        if existing_data.size > 0:
            merged_data = np.concatenate([existing_data, new_data], axis=0)
        else:
            merged_data = new_data
        # 保存npy
        np.save(total_file_path, merged_data)

    # 输出合并结果
    total_after_merge = len(merged_data) if is_json_type else merged_data.shape[0]
    print(f"[{data_type}] 合并完成：新增{len(valid_samples)}个样本，总样本数：{total_after_merge}")
    print(f"[{data_type}] 保存路径：{total_file_path}\n")


def main():
    # 配置样本根目录（根据你的实际路径修改，确保包含sample_XXXX文件夹）
    root_dir = "./heat_dataset_new"

    # 批量合并所有数据类型（新增"components"）
    target_data_types = [
        "cooling_mask",
        "heat_source",
        "sdf",
        "temperature",
        "heat_source_new.npy",
        "components"  # 加入components的JSON合并
    ]

    for data_type in target_data_types:
        merge_single_data_type(root_dir, data_type)

    print("=" * 50)
    print("所有数据类型合并操作已完成！")
    print(f"汇总文件目录：{os.path.join(root_dir, 'all_samples')}")
    print("=" * 50)


if __name__ == "__main__":
    main()