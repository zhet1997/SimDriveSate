import os
import numpy as np
import shutil


def delete_samples(sample_paths, confirm=True):
    """
    删除指定的样本文件夹

    参数说明：
    sample_paths: list - 要删除的样本文件夹完整路径列表
    confirm: bool - 是否需要确认后再删除，默认为True
    """
    if not sample_paths:
        print("没有样本需要删除")
        return

    print(f"\n准备删除 {len(sample_paths)} 个样本")
    if confirm:
        # 显示前5个样本作为示例
        print("将要删除的样本示例：")
        for path in sample_paths[:5]:
            print(f"  {path}")
        if len(sample_paths) > 5:
            print(f"  ...以及其他 {len(sample_paths) - 5} 个样本")

        # 确认删除
        response = input("是否确认删除这些样本？(y/n): ").strip().lower()
        if response != 'y':
            print("已取消删除操作")
            return

    # 执行删除
    deleted_count = 0
    for path in sample_paths:
        try:
            if os.path.exists(path) and os.path.isdir(path):
                shutil.rmtree(path)
                deleted_count += 1
                # 每删除10个显示一次进度
                if deleted_count % 10 == 0:
                    print(f"已删除 {deleted_count}/{len(sample_paths)} 个样本")
        except Exception as e:
            print(f"删除 {path} 失败: {str(e)}")

    print(f"删除操作完成，成功删除 {deleted_count}/{len(sample_paths)} 个样本")


def check_heat_samples(root_dir, total_samples, sample_prefix="sample_", num_digits=4):
    """
    检查热数据集：样本连续性、文件完整性、temperature.npy最大值

    参数说明：
    root_dir: str - 数据集根路径
    total_samples: int - 预期样本总数
    sample_prefix: str - 样本文件夹前缀
    num_digits: int - 样本序号的位数
    """
    # 初始化结果记录
    missing_samples = []  # 缺失的样本文件夹
    missing_files_samples = []  # 样本文件夹存在但缺失部分文件
    missing_npy = []  # 存在文件夹但缺失temperature.npy的样本
    npy_corrupted = []  # temperature.npy损坏的样本
    max_temp_exceed = []  # 温度最大值≥400K的样本
    valid_samples = []  # 完全正常的样本

    # 存储各种问题样本的完整路径（用于可能的删除操作）
    problem_sample_paths = {
        "missing_files": [],
        "missing_npy": [],
        "npy_corrupted": [],
        "max_temp_exceed": []
    }

    # 生成预期的样本文件夹列表
    expected_sample_folders = [
        f"{sample_prefix}{str(i).zfill(num_digits)}"
        for i in range(1, total_samples + 1)
    ]

    # 每个样本应包含的文件列表
    expected_files = [
        "cooling_sdf.npy",
        "cooling_sdf.png",
        "heat_source.npy",
        "heat_source.png",
        "layout.png",
        "sample_info.json",
        "sdf.npy",
        "sdf.png",
        "temperature.npy",
        "temperature.png"
    ]

    # 遍历检查每个预期样本
    for sample_folder in expected_sample_folders:
        sample_path = os.path.join(root_dir, sample_folder)

        # 检查样本文件夹是否存在
        if not os.path.exists(sample_path) or not os.path.isdir(sample_path):
            missing_samples.append(sample_folder)
            continue

        # 检查文件夹内是否包含所有预期文件
        missing_files = []
        for file in expected_files:
            file_path = os.path.join(sample_path, file)
            if not os.path.exists(file_path) or not os.path.isfile(file_path):
                missing_files.append(file)
        if missing_files:
            missing_files_samples.append({
                "sample": sample_folder,
                "missing_files": missing_files
            })
            problem_sample_paths["missing_files"].append(sample_path)

        # 检查文件夹内是否有 temperature.npy
        npy_path = os.path.join(sample_path, "temperature.npy")
        if not os.path.exists(npy_path) or not os.path.isfile(npy_path):
            missing_npy.append(sample_folder)
            problem_sample_paths["missing_npy"].append(sample_path)
            continue  # 缺失npy，跳过后续npy相关检查

        # 读取npy文件，检查温度最大值是否<400K
        try:
            temp_data = np.load(npy_path)
            max_temp = np.max(temp_data)

            # 判断最大值是否超标
            if max_temp >= 400:
                max_temp_exceed.append({
                    "sample": sample_folder,
                    "max_temp": round(max_temp, 2)
                })
                problem_sample_paths["max_temp_exceed"].append(sample_path)
            else:
                valid_samples.append({
                    "sample": sample_folder,
                    "max_temp": round(max_temp, 2)
                })

        # 处理npy文件损坏/读取失败的情况
        except (IOError, ValueError, EOFError) as e:
            npy_corrupted.append({
                "sample": sample_folder,
                "error": str(e)[:50]
            })
            problem_sample_paths["npy_corrupted"].append(sample_path)

    # 输出检查报告
    print("=" * 80)
    print(f"热数据集检查报告 | 根路径：{root_dir} | 预期样本总数：{total_samples}")
    print("=" * 80)

    # 1. 样本连续性结果
    print(f"\n1. 样本连续性检查：")
    print(f"   - 预期样本数：{total_samples}")
    print(f"   - 实际存在样本数：{total_samples - len(missing_samples)}")
    print(f"   - 缺失样本数：{len(missing_samples)}")
    if missing_samples:
        print(f"   - 缺失样本列表（前20个）：{missing_samples[:20]}")
        if len(missing_samples) > 20:
            print(f"   - 还有 {len(missing_samples)-20} 个缺失样本未显示")

    # 2. 文件完整性检查结果
    print(f"\n2. 样本文件完整性检查（每个样本应包含{len(expected_files)}个文件）：")
    print(f"   - 存在但缺失部分文件的样本数：{len(missing_files_samples)}")
    if missing_files_samples:
        print(f"   - 缺失文件的样本示例（前5个）：")
        for item in missing_files_samples[:5]:
            print(f"     样本 {item['sample']} 缺失：{item['missing_files']}")

    # 3. temperature.npy存在性结果
    print(f"\n3. temperature.npy存在性检查：")
    print(f"   - 存在文件夹但缺失npy的样本数：{len(missing_npy)}")
    if missing_npy:
        print(f"   - 缺失npy的样本列表（前20个）：{missing_npy[:20]}")

    # 4. temperature.npy完整性检查
    print(f"\n4. temperature.npy完整性检查：")
    print(f"   - 损坏/无法读取的npy文件数：{len(npy_corrupted)}")
    if npy_corrupted:
        for item in npy_corrupted[:5]:  # 只显示前5个错误
            print(f"   - 样本 {item['sample']}：错误信息：{item['error']}")

    # 5. 温度最大值检查
    print(f"\n5. 温度最大值检查（要求<400K）：")
    print(f"   - 最大值超标的样本数：{len(max_temp_exceed)}")
    if max_temp_exceed:
        print(f"   - 超标样本详情（样本名 | 最大温度(K)）：")
        for item in max_temp_exceed:
            print(f"     {item['sample']} | {item['max_temp']}")

    # 6. 完全正常的样本统计
    print(f"\n6. 完全正常的样本统计：")
    print(f"   - 正常样本数：{len(valid_samples)}")

    # 返回检查结果和问题样本路径，供外部控制删除
    return {
        "missing_samples": missing_samples,
        "missing_files_samples": missing_files_samples,
        "missing_npy": missing_npy,
        "npy_corrupted": npy_corrupted,
        "max_temp_exceed": max_temp_exceed,
        "valid_samples": valid_samples,
        "problem_sample_paths": problem_sample_paths
    }


# -------------------------- 自定义参数和操作 --------------------------
if __name__ == "__main__":
    # 1. 自定义参数（根据实际数据集修改根目录）
    ROOT_DIR = './heat_dataset_new_9_16'  # 数据集根目录
    TOTAL_SAMPLES = 3000  # 预期样本总数
    SAMPLE_PREFIX = "sample_"  # 样本文件夹前缀
    NUM_DIGITS = 4  # 样本序号的位数

    # 2. 执行检查
    check_results = check_heat_samples(
        root_dir=ROOT_DIR,
        total_samples=TOTAL_SAMPLES,
        sample_prefix=SAMPLE_PREFIX,
        num_digits=NUM_DIGITS
    )

    # 3. 删除温度超过400K的样本（如需删除，取消下方注释）
    # delete_samples(check_results["problem_sample_paths"]["max_temp_exceed"])

    # （可选）取消下方注释，可删除其他问题样本
    # delete_samples(check_results["problem_sample_paths"]["missing_files"])  # 删除缺失文件的样本
    # delete_samples(check_results["problem_sample_paths"]["missing_npy"])    # 删除缺失npy的样本
    # delete_samples(check_results["problem_sample_paths"]["npy_corrupted"])  # 删除损坏npy的样本

    print("\n检查和操作已完成。")