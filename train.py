import os
import json
import numpy as np
from typing import List, Dict, Tuple, Any
from scipy.interpolate import griddata
import sys
import re

# ====================== 1. 基础配置与核心工具函数 ======================
SOLVER_MODULE_PATH = "/data/zxr/inr/SimDriveSate/pythonForFenics"
sys.path.append(SOLVER_MODULE_PATH)
from test_fenicsx_solver_new import TemperatureFieldSolver

CONFIG = {
    "test_mode": True,
    "test_max_samples": 5,
    "big_dataset_root": "./heat_dataset_new_new",
    "small_dataset_root": "./heat_0919",
    "error_samples_dir": "./error_samples",
    "target_error_str": "'<' not supported between instances of 'float' and 'str'",
    "yaml_config": {
        "power_step": 0.05,
        "power_ranges": {"low": [5.0, 20.0], "high": [30.0, 50.0]},  # high是列表
        "component_num_range": {"min": 10, "max": 20},
        "shape_probs": {"rect": 0.55, "circle": 0.15, "capsule": 0.3}
    },
    "small_param_limits": {
        "layout_domain": {"min": 0.8, "max": 1.2},
        "boundary_temperature": {"min": 265.0, "max": 275.0, "precision": 2},
        "material_kappa": 1.155,
        "component": {
            "dimensions": {
                "rect_width": [0.120, 0.235],
                "rect_height": [0.110, 0.225],
                "circle_radius": [0.060, 0.110],
                "capsule_length": [0.150, 0.220],
                "capsule_width": [0.050, 0.090],
                "precision": 3
            },
            "center": {"precision": 3}
        },
        "cooling_line": {
            "length": {"min": 0.05, "max": 0.30, "precision": 2},
            "endpoints": {"precision": 3}
        }
    },
    "alpha_range": (0.6, 0.85),
    "num_small_samples": 5500,
    "mesh_size": (256, 256),
    "overlap_check": {"threshold": 0.002, "max_attempts": 15},
    "units": {
        "length": "meter (m)",
        "temperature": "Kelvin (K)",
        "total_power": "Watt (W)",
        "heat_flux": "Watt per square meter (W/m²)",
        "thermal_conductivity": "Watt per meter Kelvin (W/(m·K))"
    }
}


# 修复：支持解析列表索引（如high[0]）的配置路径
def get_config_value(config_path: str, field_name: str) -> Any:
    """
    通过路径获取配置值，支持字典（.）和列表（[index]）访问
    示例：get_config_value("yaml_config.power_ranges.high[0]", "高功率最小值")
    """
    # 拆分路径为部分（支持字典键和列表索引）
    parts = re.split(r'(?<=\w)\.(?=\w)|\[(?=\d+\])', config_path)
    parts = [p.replace(']', '').strip() for p in parts if p.strip()]

    current = CONFIG
    try:
        for part in parts:
            # 检查是否是列表索引（数字）
            if part.isdigit():
                part = int(part)
                # 确保当前对象是列表
                if not isinstance(current, list):
                    raise TypeError(f"路径'{config_path}'中'{part}'是索引，但父对象不是列表")
                current = current[part]
            else:
                # 字典键访问
                if not isinstance(current, dict):
                    raise TypeError(f"路径'{config_path}'中'{part}'是键，但父对象不是字典")
                current = current[part]

        # 检查是否误将"min"/"max"作为值
        if isinstance(current, str) and current in ["min", "max"]:
            raise ValueError(f"配置值错误：路径'{config_path}'的值为'{current}'（可能误用了键名）")
        return current
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"配置路径'{config_path}'访问失败：{str(e)}")


# ====================== 2. 其他工具函数（保持不变，使用修复后的get_config_value） ======================
def is_multiple_of_0_05(value: float) -> bool:
    value = to_float(value, "is_multiple_of_0_05参数")
    return abs(round(value / 0.05) * 0.05 - value) < 1e-8


def round_to_0_05(value: float) -> float:
    value = to_float(value, "round_to_0_05参数")
    return round(value / 0.05) * 0.05


def to_float(value: Any, field_name: str) -> float:
    if isinstance(value, (float, int)):
        return float(value)
    if isinstance(value, str):
        if value in ["min", "max"]:
            save_error_data({
                "value": value,
                "field": field_name,
                "error": "值为'min'或'max'，可能误用了配置键名"
            }, "invalid_min_max_value")
            raise ValueError(f"字段[{field_name}]值为'{value}'，这是配置键名，不应作为数值使用")

        cleaned = ''.join([c for c in value if c.isdigit() or c in ['.', '-', '+']])
        if not cleaned:
            save_error_data({"value": value, "field": field_name, "error": "清洗后为空"}, "string_clean_error")
            raise ValueError(f"字段[{field_name}]无法转换为数字，原始值：{value}（清洗后为空）")
        try:
            return float(cleaned)
        except ValueError:
            save_error_data({"value": value, "cleaned": cleaned, "field": field_name}, "string_convert_error")
            raise ValueError(f"字段[{field_name}]转换失败，原始值：{value}，清洗后：{cleaned}")

    save_error_data({
        "value": value,
        "type": str(type(value)),
        "field": field_name,
        "error": "非数字/字符串类型"
    }, "type_error")
    raise TypeError(f"字段[{field_name}]类型错误（{type(value)}），无法转换为float，值：{str(value)[:100]}")


def save_error_data(data: Dict, error_type: str):
    os.makedirs(CONFIG["error_samples_dir"], exist_ok=True)
    timestamp = np.datetime64('now').astype(str).replace('T', '_').replace(':', '-')
    filename = f"{error_type}_{timestamp}.json"
    filepath = os.path.join(CONFIG["error_samples_dir"], filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"📄 错误数据已保存至：{filepath}")


def recursive_convert_numeric_fields(data: Any, parent_path: str = "") -> Any:
    if isinstance(data, dict):
        converted = {}
        for key, value in data.items():
            current_path = f"{parent_path}.{key}" if parent_path else key
            if key in ["layout_domain", "total_power", "width", "height", "radius"]:
                if isinstance(value, str) and value in ["min", "max"]:
                    save_error_data({
                        "path": current_path,
                        "value": value,
                        "error": "数值字段使用了'min'/'max'作为值"
                    }, "numeric_field_min_max_error")
                    raise ValueError(f"路径[{current_path}]的值为'{value}'，这是配置键名，不应作为数值")
            converted[key] = recursive_convert_numeric_fields(value, current_path)
        return converted
    elif isinstance(data, list):
        converted = []
        for idx, item in enumerate(data):
            current_path = f"{parent_path}[{idx}]" if parent_path else f"[{idx}]"
            converted.append(recursive_convert_numeric_fields(item, current_path))
        return converted
    elif isinstance(data, str) and any(c in data for c in ['.', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']):
        try:
            return to_float(data, parent_path)
        except:
            return data
    else:
        return data


def filter_big_samples(big_root: str, min_needed: int) -> List[str]:
    suitable_samples = []
    for sample_dir in os.listdir(big_root):
        if len(suitable_samples) >= min_needed:
            break
        sample_path = os.path.join(big_root, sample_dir)
        json_path = os.path.join(sample_path, "sample_info.json")
        if not os.path.exists(json_path):
            print(f"⚠️  跳过缺失JSON：{sample_dir}")
            continue
        try:
            with open(json_path, "r") as f:
                raw_info = json.load(f)
            info = recursive_convert_numeric_fields(raw_info)

            layout_w = to_float(info["layout_domain"][0], f"{sample_dir}.layout_domain[0]")
            layout_h = to_float(info["layout_domain"][1], f"{sample_dir}.layout_domain[1]")
            info["layout_domain"] = [layout_w, layout_h]

            # 修复：使用正确解析列表索引的路径
            min_comp = to_float(
                get_config_value("yaml_config.component_num_range.min", "component_num_range.min"),
                "component_num_range.min"
            )
            max_comp = to_float(
                get_config_value("yaml_config.component_num_range.max", "component_num_range.max"),
                "component_num_range.max"
            )
            components = info.get("components", [])
            comp_count = len(components)
            if not (min_comp <= comp_count <= max_comp):
                continue

            min_layout = to_float(1.0, "布局域最小值")
            max_layout = to_float(1.5, "布局域最大值")
            if not (min_layout <= layout_w <= max_layout and min_layout <= layout_h <= max_layout):
                continue

            all_power_valid = True
            for comp in components:
                power = to_float(comp.get("total_power", 0), f"{sample_dir}.components[{comp.get('id')}].total_power")
                comp["total_power"] = power
                if not is_multiple_of_0_05(power):
                    all_power_valid = False
                    break
                # 修复：正确访问high列表的第一个元素
                high_power_min = to_float(
                    get_config_value("yaml_config.power_ranges.high[0]", "power_ranges.high[0]"),
                    "power_ranges.high[0]"
                )
                comp["is_high_power"] = power >= high_power_min
            if all_power_valid:
                suitable_samples.append(sample_path)
                if len(suitable_samples) % 100 == 0:
                    print(f"📌 已筛选{len(suitable_samples)}个样本，最后一个：{sample_dir}")
        except Exception as e:
            print(f"⚠️  解析样本{sample_dir}失败：{str(e)}，跳过")
            continue
    while len(suitable_samples) < min_needed:
        suitable_samples.extend(suitable_samples[:min_needed - len(suitable_samples)])
    print(f"✅ 基础样本数：{len(suitable_samples)}")
    return suitable_samples


# 以下函数（calculate_valid_alpha、get_component_bbox、check_overlap等）保持不变，
# 但确保内部使用get_config_value时路径格式正确（如"yaml_config.power_ranges.high[0]"）
# ====================== 3. 剩余函数省略（与之前版本一致） ======================

def calculate_valid_alpha(big_layout: Tuple[float, float]) -> float:
    big_w = to_float(big_layout[0], "big_layout[0]")
    big_h = to_float(big_layout[1], "big_layout[1]")
    small_min = to_float(
        get_config_value("small_param_limits.layout_domain.min", "small_layout.min"),
        "small_layout.min"
    )
    small_max = to_float(
        get_config_value("small_param_limits.layout_domain.max", "small_layout.max"),
        "small_layout.max"
    )
    alpha_min_w = small_min / big_w
    alpha_max_w = small_max / big_w
    alpha_min_h = small_min / big_h
    alpha_max_h = small_max / big_h
    alpha_low = max(
        to_float(get_config_value("alpha_range[0]", "alpha_range.min"), "alpha_range.min"),
        alpha_min_w,
        alpha_min_h
    )
    alpha_high = min(
        to_float(get_config_value("alpha_range[1]", "alpha_range.max"), "alpha_range.max"),
        alpha_max_w,
        alpha_max_h
    )
    if to_float(alpha_low, "alpha_low") > to_float(alpha_high, "alpha_high"):
        raise ValueError(f"无有效α！基础布局域{[big_w, big_h]}，α需在[{alpha_low:.3f},{alpha_high:.3f}]")
    return round(np.random.uniform(alpha_low, alpha_high), 4)


def get_component_bbox(comp: Dict) -> Tuple[float, float, float, float]:
    cx = to_float(comp["center"][0], f"comp{comp.get('id')}.center[0]")
    cy = to_float(comp["center"][1], f"comp{comp.get('id')}.center[1]")
    shape = comp["shape"]
    threshold = to_float(
        get_config_value("overlap_check.threshold", "overlap_check.threshold"),
        "overlap_check.threshold"
    ) / 2
    rotation = to_float(comp.get("rotation", 0), f"comp{comp.get('id')}.rotation")
    if shape == "rect":
        w = to_float(comp["width"], f"comp{comp.get('id')}.width")
        h = to_float(comp["height"], f"comp{comp.get('id')}.height")
        return (cx - w / 2 - threshold, cy - h / 2 - threshold,
                cx + w / 2 + threshold, cy + h / 2 + threshold)
    elif shape == "circle":
        r = to_float(comp["radius"], f"comp{comp.get('id')}.radius")
        return (cx - r - threshold, cy - r - threshold,
                cx + r + threshold, cy + r + threshold)
    elif shape == "capsule":
        length = to_float(comp["length"], f"comp{comp.get('id')}.length")
        width = to_float(comp["width"], f"comp{comp.get('id')}.width")
        r = width / 2
        if rotation == 90:
            length, width = width, length
        return (cx - length / 2 - r - threshold, cy - r - threshold,
                cx + length / 2 + r + threshold, cy + r + threshold)
    else:
        raise ValueError(f"未知形状：{shape}")


def check_overlap(comp1: Dict, comp2: Dict) -> bool:
    x1_min, y1_min, x1_max, y1_max = get_component_bbox(comp1)
    x2_min, y2_min, x2_max, y2_max = get_component_bbox(comp2)
    if (to_float(x1_max, "x1_max") < to_float(x2_min, "x2_min")) or (
            to_float(x2_max, "x2_max") < to_float(x1_min, "x1_min")):
        return False
    if (to_float(y1_max, "y1_max") < to_float(y2_min, "y2_min")) or (
            to_float(y2_max, "y2_max") < to_float(y1_min, "y1_min")):
        return False
    return True


def adjust_overlapping_components(components: List[Dict], layout_domain: Tuple[float, float]) -> List[Dict]:
    layout_w = to_float(layout_domain[0], "layout_w")
    layout_h = to_float(layout_domain[1], "layout_h")
    max_attempts = to_float(
        get_config_value("overlap_check.max_attempts", "overlap_check.max_attempts"),
        "overlap_check.max_attempts"
    )
    for i in range(len(components)):
        for j in range(i + 1, len(components)):
            comp_i = components[i].copy()
            comp_j = components[j].copy()
            attempts = 0
            while check_overlap(comp_i, comp_j) and attempts < max_attempts:
                cx_i = to_float(comp_i["center"][0], f"comp{i}.center[0]")
                cy_i = to_float(comp_i["center"][1], f"comp{i}.center[1]")
                dx = np.random.uniform(-0.003, 0.003)
                dy = np.random.uniform(-0.003, 0.003)
                i_bbox = get_component_bbox(comp_i)
                i_w = i_bbox[2] - i_bbox[0]
                i_h = i_bbox[3] - i_bbox[1]
                new_cx = max(i_w / 2, min(layout_w - i_w / 2, cx_i + dx))
                new_cy = max(i_h / 2, min(layout_h - i_h / 2, cy_i + dy))
                new_cx = round(new_cx,
                               get_config_value("small_param_limits.component.center.precision", "center.precision"))
                new_cy = round(new_cy,
                               get_config_value("small_param_limits.component.center.precision", "center.precision"))
                comp_i["center"] = [new_cx, new_cy]
                components[i] = comp_i
                attempts += 1
            if check_overlap(comp_i, comp_j):
                raise RuntimeError(f"元件{i}与{j}微调{max_attempts}次后仍重叠，样本无效")
    return components


def scale_param(value: float, alpha: float, param_type: str, shape: str = None, rotation: int = 0,
                is_high_power: bool = False) -> float:
    value = to_float(value, f"scale_param.value({param_type})")
    alpha = to_float(alpha, "scale_param.alpha")
    precision = 2

    if param_type == "component_power":
        scaled_val = value * (alpha ** 2)
        scaled_val_0_05 = round_to_0_05(scaled_val)
        if is_high_power:
            high_min = to_float(get_config_value("yaml_config.power_ranges.high[0]", "high_power_min"),
                                "high_power_min")
            high_max = to_float(get_config_value("yaml_config.power_ranges.high[1]", "high_power_max"),
                                "high_power_max")
            final_val = max(high_min, min(scaled_val_0_05, high_max))
        else:
            low_min = to_float(get_config_value("yaml_config.power_ranges.low[0]", "low_power_min"), "low_power_min")
            low_max = to_float(get_config_value("yaml_config.power_ranges.low[1]", "low_power_max"), "low_power_max")
            final_val = max(low_min, min(scaled_val_0_05, low_max))
        final_val = round_to_0_05(final_val)
        if np.random.rand() < 0.1:
            print(f"🔧 功率缩放：原{value}W（{'高' if is_high_power else '低'}）→ 最终{final_val}W")
        return final_val

    elif param_type in ["layout_w", "layout_h"]:
        scaled_val = value * alpha
        min_val = to_float(get_config_value("small_param_limits.layout_domain.min", "layout_min"), "layout_min")
        max_val = to_float(get_config_value("small_param_limits.layout_domain.max", "layout_max"), "layout_max")
        final_val = max(min_val, min(scaled_val, max_val))
        precision = 1 if final_val.is_integer() else 2
        return round(final_val, precision)

    elif param_type in ["rect_width", "rect_height", "circle_radius", "capsule_length", "capsule_width"]:
        scaled_val = value * alpha
        if param_type == "rect_width":
            min_val, max_val = get_config_value("small_param_limits.component.dimensions.rect_width", "rect_width范围")
        elif param_type == "rect_height":
            min_val, max_val = get_config_value("small_param_limits.component.dimensions.rect_height",
                                                "rect_height范围")
        elif param_type == "circle_radius":
            min_val, max_val = get_config_value("small_param_limits.component.dimensions.circle_radius",
                                                "circle_radius范围")
        elif param_type == "capsule_length":
            if rotation == 90:
                min_val, max_val = get_config_value("small_param_limits.component.dimensions.capsule_width",
                                                    "capsule_length(旋转)范围")
            else:
                min_val, max_val = get_config_value("small_param_limits.component.dimensions.capsule_length",
                                                    "capsule_length范围")
        elif param_type == "capsule_width":
            if rotation == 90:
                min_val, max_val = get_config_value("small_param_limits.component.dimensions.capsule_length",
                                                    "capsule_width(旋转)范围")
            else:
                min_val, max_val = get_config_value("small_param_limits.component.dimensions.capsule_width",
                                                    "capsule_width范围")
        min_val = to_float(min_val, f"{param_type}.min")
        max_val = to_float(max_val, f"{param_type}.max")
        final_val = max(min_val, min(scaled_val, max_val))
        return round(final_val,
                     get_config_value("small_param_limits.component.dimensions.precision", "dimensions.precision"))

    elif param_type == "boundary_temp":
        scaled_val = value
        min_val = to_float(get_config_value("small_param_limits.boundary_temperature.min", "boundary_temp.min"),
                           "boundary_temp.min")
        max_val = to_float(get_config_value("small_param_limits.boundary_temperature.max", "boundary_temp.max"),
                           "boundary_temp.max")
        final_val = max(min_val, min(scaled_val, max_val))
        return round(final_val,
                     get_config_value("small_param_limits.boundary_temperature.precision", "boundary_temp.precision"))

    elif param_type == "coordinate":
        scaled_val = value * alpha
        max_layout = to_float(
            get_config_value("small_param_limits.layout_domain.max", "max_layout"),
            "max_layout"
        )
        final_val = max(0.0, min(max_layout, scaled_val))
        return round(final_val, get_config_value("small_param_limits.component.center.precision", "center.precision"))

    elif param_type == "cooling_length":
        scaled_val = value * alpha
        min_val = to_float(get_config_value("small_param_limits.cooling_line.length.min", "cooling_length.min"),
                           "cooling_length.min")
        max_val = to_float(get_config_value("small_param_limits.cooling_line.length.max", "cooling_length.max"),
                           "cooling_length.max")
        final_val = max(min_val, min(scaled_val, max_val))
        return round(final_val,
                     get_config_value("small_param_limits.cooling_line.length.precision", "cooling_length.precision"))

    else:
        raise ValueError(f"未知参数类型：{param_type}")


def scale_sample(big_sample_path: str, alpha: float) -> Dict:
    sample_name = os.path.basename(big_sample_path)
    big_json = os.path.join(big_sample_path, "sample_info.json")
    with open(big_json, "r") as f:
        raw_big_info = json.load(f)
    big_info = recursive_convert_numeric_fields(raw_big_info)
    save_error_data({"sample": sample_name, "converted_data": big_info}, "converted_sample_debug")

    small_info = {}
    small_info["scaling_info"] = {
        "alpha": alpha,
        "source_big_sample": sample_name
    }

    big_layout_w = to_float(big_info["layout_domain"][0], f"{sample_name}.layout_domain[0]")
    big_layout_h = to_float(big_info["layout_domain"][1], f"{sample_name}.layout_domain[1]")
    small_info["layout_domain"] = [
        scale_param(big_layout_w, alpha, "layout_w"),
        scale_param(big_layout_h, alpha, "layout_h")
    ]

    boundary_temp = to_float(big_info["boundary_temperature"], f"{sample_name}.boundary_temperature")
    small_info["boundary_temperature"] = scale_param(boundary_temp, alpha, "boundary_temp")

    small_info["material_kappa"] = get_config_value("small_param_limits.material_kappa", "material_kappa")

    small_components = []
    layout_domain = small_info["layout_domain"]
    for big_comp in big_info["components"]:
        comp_id = big_comp.get("id", "unknown")
        small_comp = big_comp.copy()
        shape = big_comp["shape"]
        rotation = to_float(big_comp.get("rotation", 0), f"{sample_name}.comp{comp_id}.rotation")
        is_high_power = big_comp.get("is_high_power", False)

        if shape == "rect":
            width = to_float(big_comp["width"], f"{sample_name}.comp{comp_id}.width")
            height = to_float(big_comp["height"], f"{sample_name}.comp{comp_id}.height")
            small_comp["width"] = scale_param(width, alpha, "rect_width")
            small_comp["height"] = scale_param(height, alpha, "rect_height")
        elif shape == "circle":
            radius = to_float(big_comp["radius"], f"{sample_name}.comp{comp_id}.radius")
            small_comp["radius"] = scale_param(radius, alpha, "circle_radius")
        elif shape == "capsule":
            length = to_float(big_comp["length"], f"{sample_name}.comp{comp_id}.length")
            width = to_float(big_comp["width"], f"{sample_name}.comp{comp_id}.width")
            small_comp["length"] = scale_param(length, alpha, "capsule_length", rotation=rotation)
            small_comp["width"] = scale_param(width, alpha, "capsule_width", rotation=rotation)
            small_comp["rotation"] = rotation

        cx = to_float(big_comp["center"][0], f"{sample_name}.comp{comp_id}.center[0]")
        cy = to_float(big_comp["center"][1], f"{sample_name}.comp{comp_id}.center[1]")
        small_comp["center"] = [
            scale_param(cx, alpha, "coordinate"),
            scale_param(cy, alpha, "coordinate")
        ]

        power = to_float(big_comp["total_power"], f"{sample_name}.comp{comp_id}.total_power")
        small_comp["total_power"] = scale_param(
            power, alpha, "component_power",
            shape=shape, rotation=rotation, is_high_power=is_high_power
        )
        small_comp["is_high_power"] = is_high_power

        if shape == "rect":
            small_comp["area"] = small_comp["width"] * small_comp["height"]
        elif shape == "circle":
            small_comp["area"] = np.pi * (small_comp["radius"] ** 2)
        elif shape == "capsule":
            rect_area = small_comp["length"] * small_comp["width"]
            circle_area = np.pi * ((small_comp["width"] / 2) ** 2)
            small_comp["area"] = rect_area + circle_area
        small_comp["power"] = small_comp["total_power"] / small_comp["area"]

        small_components.append(small_comp)

    small_components = adjust_overlapping_components(small_components, layout_domain)
    small_info["components"] = small_components

    small_cooling_lines = []
    for line_idx, big_line in enumerate(big_info["cooling_lines"]):
        small_line = big_line.copy()
        length = to_float(big_line["length"], f"{sample_name}.cooling_line[{line_idx}].length")
        small_line["length"] = scale_param(length, alpha, "cooling_length")
        small_line["endpoints"] = [
            [scale_param(to_float(p, f"{sample_name}.cooling_line[{line_idx}].endpoints[0][{p_idx}]"),
                         alpha, "coordinate") for p_idx, p in enumerate(big_line["endpoints"][0])],
            [scale_param(to_float(p, f"{sample_name}.cooling_line[{line_idx}].endpoints[1][{p_idx}]"),
                         alpha, "coordinate") for p_idx, p in enumerate(big_line["endpoints"][1])]
        ]
        small_line["edge"] = big_line["edge"]
        small_cooling_lines.append(small_line)
    small_info["cooling_lines"] = small_cooling_lines

    small_info["units"] = get_config_value("units", "units")

    for comp in small_components:
        comp_id = comp.get("id", "unknown")
        power = to_float(comp["total_power"], f"small_comp{comp_id}.total_power")
        high_min = to_float(get_config_value("yaml_config.power_ranges.high[0]", "final_check.high_min"),
                            "final_check.high_min")
        high_max = to_float(get_config_value("yaml_config.power_ranges.high[1]", "final_check.high_max"),
                            "final_check.high_max")
        low_min = to_float(get_config_value("yaml_config.power_ranges.low[0]", "final_check.low_min"),
                           "final_check.low_min")
        low_max = to_float(get_config_value("yaml_config.power_ranges.low[1]", "final_check.low_max"),
                           "final_check.low_max")

        if comp["is_high_power"]:
            if not (high_min <= power <= high_max):
                raise RuntimeError(f"高功率元件{comp_id}功率{power}W不在30-50W区间")
        else:
            if not (low_min <= power <= low_max):
                raise RuntimeError(f"低功率元件{comp_id}功率{power}W不在5-20W区间")
        if not is_multiple_of_0_05(power):
            raise RuntimeError(f"元件{comp_id}功率{power}W不是0.05的倍数")

    return small_info


def solve_small_temperature(small_config: Dict) -> Tuple[np.ndarray, np.ndarray]:
    solver = TemperatureFieldSolver(
        layout_domain=tuple(small_config["layout_domain"]),
        mesh_size=get_config_value("mesh_size", "mesh_size"),
        u0=small_config["boundary_temperature"],
        tolerance=1e-8,
        kappa=small_config["material_kappa"]
    )
    solver.set_boundary_conditions([line["endpoints"] for line in small_config["cooling_lines"]])
    heat_sources = []
    for comp in small_config["components"]:
        src = {
            "shape": comp["shape"],
            "center": comp["center"],
            "power": comp["power"],
            "total_power": comp["total_power"]
        }
        if comp["shape"] == "rect":
            src["width"], src["height"] = comp["width"], comp["height"]
        elif comp["shape"] == "circle":
            src["radius"] = comp["radius"]
        elif comp["shape"] == "capsule":
            src["length"], src["width"] = comp["length"], comp["width"]
            src["rotation"] = comp["rotation"]
        heat_sources.append(src)
    heat_matrix = solver.generate_source_matrix(heat_sources)
    u_sol, func_space = solver.solve()
    dof_coords = func_space.tabulate_dof_coordinates()
    x, y = dof_coords[:, 0], dof_coords[:, 1]
    sol_vals = u_sol.x.array
    N, M = get_config_value("mesh_size", "mesh_size")
    layout_w, layout_h = small_config["layout_domain"]
    x_grid = np.linspace(layout_w / M / 2, layout_w - layout_w / M / 2, M)
    y_grid = np.linspace(layout_h / N / 2, layout_h - layout_h / N / 2, N)
    X, Y = np.meshgrid(x_grid, y_grid, indexing="xy")
    temp_matrix = griddata((x, y), sol_vals, (X, Y), method="cubic")
    temp_matrix[np.isnan(temp_matrix)] = small_config["boundary_temperature"]
    return temp_matrix, heat_matrix


def save_small_sample(small_config: Dict, temp_matrix: np.ndarray, heat_matrix: np.ndarray, save_idx: int):
    sample_name = f"small_sample_{save_idx:04d}"
    sample_path = os.path.join(CONFIG["small_dataset_root"], sample_name)
    os.makedirs(sample_path, exist_ok=True)
    json_path = os.path.join(sample_path, "sample_info.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(small_config, f, indent=2, ensure_ascii=False)
    np.save(os.path.join(sample_path, "temperature.npy"), temp_matrix)
    np.save(os.path.join(sample_path, "heat_source.npy"), heat_matrix)
    print(f"📊 已生成样本 {save_idx}/{CONFIG['test_max_samples' if CONFIG['test_mode'] else 'num_small_samples']}")


def generate_samples():
    os.makedirs(CONFIG["error_samples_dir"], exist_ok=True)
    try:
        assert isinstance(get_config_value("small_param_limits.layout_domain.min", "layout_domain.min"), (int, float)), \
            "配置错误：small_param_limits.layout_domain.min 不是数字"
        assert isinstance(get_config_value("small_param_limits.layout_domain.max", "layout_domain.max"), (int, float)), \
            "配置错误：small_param_limits.layout_domain.max 不是数字"

        TemperatureFieldSolver
        if not os.path.exists(CONFIG["big_dataset_root"]):
            raise FileNotFoundError(f"大数据集目录不存在：{CONFIG['big_dataset_root']}")
        big_sample_count = len([d for d in os.listdir(CONFIG["big_dataset_root"]) if
                                os.path.isdir(os.path.join(CONFIG["big_dataset_root"], d))])
        if big_sample_count == 0:
            raise ValueError("大数据集目录下无样本文件夹，请检查路径")
    except ImportError:
        raise ImportError("❌ 未找到温度场求解器，请检查SOLVER_MODULE_PATH是否正确")
    except AssertionError as e:
        raise ValueError(f"❌ 配置验证失败：{str(e)}")
    except Exception as e:
        raise ValueError(f"❌ 前置检查失败：{str(e)}")

    os.makedirs(CONFIG["small_dataset_root"], exist_ok=True)
    print(f"📁 小数据集保存路径：{CONFIG['small_dataset_root']}")
    print(f"🎯 目标：{'测试模式（最多5个样本）' if CONFIG['test_mode'] else '生成5500个样本'}")
    print(f"🔍 错误样本数据将保存至：{CONFIG['error_samples_dir']}")

    print("\n=== 第一步：筛选基础样本 ===")
    max_samples = CONFIG["test_max_samples"] if CONFIG["test_mode"] else CONFIG["num_small_samples"]
    needed_big_samples = max(10, max_samples)
    suitable_big_samples = filter_big_samples(CONFIG["big_dataset_root"], needed_big_samples)

    print("\n=== 第二步：生成小样本 ===")
    generated_count = 0
    failed_count = 0
    big_sample_idx = 0
    target_error_occurred = False

    while generated_count < max_samples and not target_error_occurred:
        big_sample_path = suitable_big_samples[big_sample_idx % len(suitable_big_samples)]
        big_sample_idx += 1
        sample_name = os.path.basename(big_sample_path)

        try:
            with open(os.path.join(big_sample_path, "sample_info.json"), "r") as f:
                raw_big_info = json.load(f)
            big_info = recursive_convert_numeric_fields(raw_big_info)
            big_layout = [
                to_float(big_info["layout_domain"][0], f"{sample_name}.layout_domain[0]_main"),
                to_float(big_info["layout_domain"][1], f"{sample_name}.layout_domain[1]_main")
            ]
            alpha = calculate_valid_alpha(big_layout)
            small_config = scale_sample(big_sample_path, alpha)
            temp_matrix, heat_matrix = solve_small_temperature(small_config)
            generated_count += 1
            save_small_sample(small_config, temp_matrix, heat_matrix, generated_count)

            if CONFIG["test_mode"] and generated_count >= CONFIG["test_max_samples"]:
                print(f"\n✅ 测试模式完成，已生成{generated_count}个样本")
                break

        except Exception as e:
            failed_count += 1
            error_msg = str(e)
            print(f"⚠️  样本{big_sample_idx}（{sample_name}）失败：{error_msg}")

            if CONFIG["target_error_str"] in error_msg:
                print(f"❌ 检测到目标错误，立即终止程序")
                target_error_occurred = True
                break

            try:
                save_error_data({
                    "sample_name": sample_name,
                    "big_sample_path": big_sample_path,
                    "error": error_msg,
                    "raw_data": raw_big_info if 'raw_big_info' in locals() else "未加载"
                }, f"sample_{sample_name}_failed")
            except:
                pass

    print("\n" + "=" * 70)
    if target_error_occurred:
        print(f"❌ 程序因目标错误终止")
    else:
        print(f"✅ 样本生成完成")
    print(f"📊 统计结果：")
    print(f"   - 成功生成：{generated_count}个")
    print(f"   - 失败样本：{failed_count}个")
    print(f"   - 错误数据保存于：{CONFIG['error_samples_dir']}")
    print("=" * 70)

    sys.exit(0 if not target_error_occurred else 1)


if __name__ == "__main__":
    generate_samples()
