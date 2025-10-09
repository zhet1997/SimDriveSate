import json
import numpy as np
import os
from sklearn.model_selection import train_test_split

# ---------------------- 1. 路径配置（不变） ----------------------
raw_data_dir = "./heat_dataset_new/all_samples"
output_data_dir = "./model/data"
os.makedirs(output_data_dir, exist_ok=True)

raw_comp_path = os.path.join(raw_data_dir, "all_components.json")
raw_cool_path = os.path.join(raw_data_dir, "all_cooling_lines.json")
raw_temp_path = os.path.join(raw_data_dir, "all_temperatures.npy")

output_paths = {
    "train_comp": os.path.join(output_data_dir, "train_comp_norm.npy"),
    "val_comp": os.path.join(output_data_dir, "val_comp_norm.npy"),
    "test_comp": os.path.join(output_data_dir, "test_comp_norm.npy"),
    "train_temp": os.path.join(output_data_dir, "train_temp_norm.npy"),
    "val_temp": os.path.join(output_data_dir, "val_temp_norm.npy"),
    "test_temp": os.path.join(output_data_dir, "test_temp_norm.npy"),
    "train_cool": os.path.join(output_data_dir, "train_cool_norm.npy"),
    "val_cool": os.path.join(output_data_dir, "val_cool_norm.npy"),
    "test_cool": os.path.join(output_data_dir, "test_cool_norm.npy"),
    "norm_params": os.path.join(output_data_dir, "normalize_params.npy")
}


# ---------------------- 2. 读取原始数据 & 提取前5000样本（不变） ----------------------
print("正在读取原始数据...")
with open(raw_comp_path, "r", encoding="utf-8") as f:
    all_components = json.load(f)
components_top5000 = all_components[:5000]

with open(raw_cool_path, "r", encoding="utf-8") as f:
    all_cooling = json.load(f)
cooling_top5000 = all_cooling[:5000]

all_temps = np.load(raw_temp_path)
temps_top5000 = all_temps[:5000]
print(f"原始数据读取完成，共提取前 {len(components_top5000)} 个样本")


# ---------------------- 3. 划分训练/验证/测试集（不变） ----------------------
print("\n正在划分训练/验证/测试集...")
indices = np.arange(5000)
train_idx, temp_idx = train_test_split(indices, test_size=0.2, random_state=42, shuffle=True)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42, shuffle=True)

# 元件数据
train_comp = [components_top5000[i] for i in train_idx]
val_comp = [components_top5000[i] for i in val_idx]
test_comp = [components_top5000[i] for i in test_idx]

# 散热线数据（后续归一化会修改特征格式）
train_cool = [cooling_top5000[i] for i in train_idx]
val_cool = [cooling_top5000[i] for i in val_idx]
test_cool = [cooling_top5000[i] for i in test_idx]

# 温度数据
train_temp = temps_top5000[train_idx]
val_temp = temps_top5000[val_idx]
test_temp = temps_top5000[test_idx]

print(f"数据集划分完成：")
print(f"训练集：{len(train_comp)}个样本，验证集：{len(val_comp)}个样本，测试集：{len(test_comp)}个样本")


# ---------------------- 4. 统计归一化参数（不变） ----------------------
def stats_train_comp_params(train_components):
    comp_max_size = 0.0
    comp_max_power = 0.0
    for comp_list in train_components:
        for comp in comp_list:
            shape = comp.get("shape", "")
            if shape == "circle":
                current_dim = comp.get("radius", 0.0)
            elif shape == "rect":
                current_dim = max(comp.get("width", 0.0), comp.get("height", 0.0))
            elif shape == "capsule":
                current_dim = max(comp.get("length", 0.0), comp.get("width", 0.0))
            else:
                continue
            if current_dim > comp_max_size:
                comp_max_size = current_dim
            current_power = comp.get("power", 0.0)
            if current_power > comp_max_power:
                comp_max_power = current_power
    return comp_max_size, comp_max_power


def stats_train_temp_params(train_temp):
    train_temp_flat = train_temp.reshape(-1)
    return train_temp_flat.mean(), train_temp_flat.std()


print("\n正在基于训练集统计归一化参数...")
comp_max_size, comp_max_power = stats_train_comp_params(train_comp)
temp_mean, temp_std = stats_train_temp_params(train_temp)
layout_size = 0.1  # 固定布局域尺寸

print(f"训练集统计结果：")
print(f"- 元件最大尺寸：{comp_max_size:.6f} m")
print(f"- 元件最大功率：{comp_max_power:.1f} W")
print(f"- 温度均值：{temp_mean:.2f} K")
print(f"- 温度标准差：{temp_std:.2f} K")
print(f"- 布局域尺寸（固定）：{layout_size} m")


# ---------------------- 5. 归一化函数（核心修改：normalize_cooling） ----------------------
def normalize_components(components, comp_max_size, comp_max_power, layout_size):
    """元件归一化（不变）：9个元件×8维=72维"""
    norm_components = []
    for comp_list in components:
        sample_norm = []
        for comp in comp_list:
            # 位置归一化
            x = comp["center"][0] / layout_size
            y = comp["center"][1] / layout_size
            sample_norm.extend([x, y])
            # 形状one-hot
            if comp["shape"] == "circle":
                sample_norm.extend([1.0, 0.0, 0.0])
            elif comp["shape"] == "rect":
                sample_norm.extend([0.0, 1.0, 0.0])
            elif comp["shape"] == "capsule":
                sample_norm.extend([0.0, 0.0, 1.0])
            # 尺寸归一化
            if comp["shape"] == "circle":
                size1 = comp["radius"] / comp_max_size
                size2 = 0.0
            elif comp["shape"] == "rect":
                size1 = comp["width"] / comp_max_size
                size2 = comp["height"] / comp_max_size
            elif comp["shape"] == "capsule":
                size1 = comp["length"] / comp_max_size
                size2 = comp["width"] / comp_max_size
            sample_norm.extend([size1, size2])
            # 功率归一化
            sample_norm.append(comp["power"] / comp_max_power)
        norm_components.append(sample_norm)
    return np.array(norm_components, dtype=np.float32)


def normalize_cooling(cooling_list, layout_size):
    """
    核心修改：散热线特征从“每条5维”扩展为“每条7维”，2条线拼接为14维
    每条线7维特征：[bottom掩码, top掩码, left掩码, right掩码, 归一化长度, 归一化起点坐标, 坐标类型标识]
    - 坐标类型标识：1=x轴（bottom/top边界），0=y轴（left/right边界）
    """
    norm_cooling = []
    for sample_cool in cooling_list:  # sample_cool：单个样本的2条散热线
        sample_feat = []  # 存储当前样本的14维特征（2条线×7维）
        for line in sample_cool:  # 遍历每条散热线
            # 1. 4维边界掩码（不变）
            edge = line["edge"]
            edge_mask = [0.0]*4
            if edge == "bottom":
                edge_mask[0] = 1.0
            elif edge == "top":
                edge_mask[1] = 1.0
            elif edge == "left":
                edge_mask[2] = 1.0
            elif edge == "right":
                edge_mask[3] = 1.0

            # 2. 1维归一化长度（不变）
            length_norm = line["length"] / layout_size

            # 3. 新增：1维归一化起点坐标（关键：保留边界内位置）
            start_point = line["endpoints"][0]  # 取散热线的起点坐标
            if edge in ["bottom", "top"]:  # 水平边界（y固定），用x坐标
                pos_norm = start_point[0] / layout_size  # x归一化到[0,1]
            else:  # 垂直边界（x固定），用y坐标
                pos_norm = start_point[1] / layout_size  # y归一化到[0,1]

            # 4. 新增：1维坐标类型标识（告诉模型坐标对应x还是y）
            coord_type = 1.0 if edge in ["bottom", "top"] else 0.0  # 1=x轴，0=y轴

            # 单条线的7维特征：拼接上述4部分
            line_feat = edge_mask + [length_norm, pos_norm, coord_type]
            sample_feat.extend(line_feat)  # 2条线拼接为14维（7+7）

        norm_cooling.append(sample_feat)  # 每个样本最终输出14维特征
    # 返回形状：(样本数, 14)
    return np.array(norm_cooling, dtype=np.float32)


def normalize_temperatures(temps, temp_mean, temp_std):
    """温度归一化（不变）"""
    return (temps - temp_mean) / temp_std


# ---------------------- 6. 执行归一化（不变，但散热线输出格式变为14维） ----------------------
print("\n正在归一化所有数据集...")
# 元件归一化（72维）
train_comp_norm = normalize_components(train_comp, comp_max_size, comp_max_power, layout_size)
val_comp_norm = normalize_components(val_comp, comp_max_size, comp_max_power, layout_size)
test_comp_norm = normalize_components(test_comp, comp_max_size, comp_max_power, layout_size)

# 散热线归一化（关键：现在输出14维，而非之前的(2,5)）
train_cool_norm = normalize_cooling(train_cool, layout_size)
val_cool_norm = normalize_cooling(val_cool, layout_size)
test_cool_norm = normalize_cooling(test_cool, layout_size)

# 温度归一化
train_temp_norm = normalize_temperatures(train_temp, temp_mean, temp_std)
val_temp_norm = normalize_temperatures(val_temp, temp_mean, temp_std)
test_temp_norm = normalize_temperatures(test_temp, temp_mean, temp_std)

print("所有数据集归一化完成")
print(f"散热线特征形状：训练集{train_cool_norm.shape} | 验证集{val_cool_norm.shape} | 测试集{test_cool_norm.shape}")  # 应输出(4000,14)、(500,14)、(500,14)


# ---------------------- 7. 保存数据（不变） ----------------------
print("\n正在保存处理后的数据...")
np.save(output_paths["train_comp"], train_comp_norm)
np.save(output_paths["val_comp"], val_comp_norm)
np.save(output_paths["test_comp"], test_comp_norm)

np.save(output_paths["train_cool"], train_cool_norm)
np.save(output_paths["val_cool"], val_cool_norm)
np.save(output_paths["test_cool"], test_cool_norm)

np.save(output_paths["train_temp"], train_temp_norm)
np.save(output_paths["val_temp"], val_temp_norm)
np.save(output_paths["test_temp"], test_temp_norm)

# 保存归一化参数（新增坐标类型标识说明，方便后续模型参考）
norm_params = np.array([
    comp_max_size,  # 0: 元件最大尺寸
    comp_max_power, # 1: 元件最大功率
    temp_mean,      # 2: 温度均值
    temp_std,       # 3: 温度标准差
    layout_size,    # 4: 布局域尺寸
    1.0,            # 5: 坐标类型标识=1 → x轴（bottom/top）
    0.0             # 6: 坐标类型标识=0 → y轴（left/right）
], dtype=np.float32)
np.save(output_paths["norm_params"], norm_params)

# 验证保存
print("数据保存完成！处理后的数据路径：")
for name, path in output_paths.items():
    if os.path.exists(path):
        print(f"✅ {name}: {path}（大小：{os.path.getsize(path) / 1024 / 1024:.2f} MB）")
    else:
        print(f"❌ {name}: {path} 保存失败")


print("\n" + "="*50)
print("所有数据处理流程完成！")
print(f"核心变化：散热线特征从(样本数,2,5)改为(样本数,14)，包含边界内位置信息")
print("后续需修改模型的「边界分支输入维度」为14（或通过MLP压缩为7维）")
print("="*50)