import os
import yaml
import random
import numpy as np
import json
import logging
import sys
import re
from typing import List, Dict, Tuple, Any
from scipy.interpolate import griddata
from shapely.geometry import LineString
from scipy.stats import truncnorm
# 最新的完整版代码 非并行程序
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)

from SeqLS import SeqLS  # 布局算法
from test_fenicsx_solver_new import TemperatureFieldSolver  # 温度场求解器
from utils import plot_sdf, plot_temperature_field, plot_layout, compute_sdf, plot_heat_source, \
    compute_cooling_mask, compute_cooling_sdf, plot_cooling_sdf  # 可视化函数

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DataGenerator:
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)

        # 加载小数精度配置
        self.decimal_precision = self.config.get("decimal_precision", {})
        self._init_default_precisions()

        # 1. 元件数量循环配置（核心）
        self.component_num_cfg = self.config["component"]["num_components_range"]
        self.min_components = self.component_num_cfg["min"]
        self.max_components = self.component_num_cfg["max"]
        self.components_step = self.component_num_cfg["step"]
        self.samples_per_num = self.component_num_cfg["samples_per_num"]

        self.cycle_length = (self.max_components - self.min_components) // self.components_step + 1
        self.samples_per_cycle = self.cycle_length * self.samples_per_num
        self._validate_component_num_config()
        logger.info(
            f"元件数量周期：{self.min_components}→...→{self.max_components}（共{self.cycle_length}个数量），"
            f"每个数量生成{self.samples_per_num}个样本，每个周期共{self.samples_per_cycle}个样本"
        )

        # 2. 功率区间配置（核心：动态识别高/低功率区间）
        self.power_ranges = self.config["component"]["power_ranges"]
        self._validate_power_ranges()
        self.power_range_funcs = self._init_power_range_funcs()
        self.force_power_proportion = self.config["component"].get("force_power_proportion", False)
        self.high_power_range_idx = self._get_high_power_range_idx()
        self.low_power_range_indices = self._get_low_power_range_indices()

        # 3. 其他元件参数
        self.layout_attempts = self.config["component"]["max_sampling_attempts"]
        self.component_distribution = self.config["component"]["distribution"]
        self.shapes = self.config["component"]["shapes"]
        self.shape_probs = self.config["component"]["shape_probs"]
        self.area_ratio_range = self.config["component"]["area_ratio_range"]
        self.area_ratio_step = self.config["component"]["area_ratio_step"]
        self.area_ratio_options = self._generate_area_ratio_options()

        # 4. 散热线段参数
        self.min_lines = self.config["cooling_lines"]["min_num"]
        self.max_lines = self.config["cooling_lines"]["max_num"]
        self.cooling_max_attempts = self.config["cooling_lines"]["max_attempts"]
        self.cooling_edges = self.config["cooling_lines"]["edges"]
        self.overlap_thresh = self.config["cooling_lines"]["overlap_threshold"]
        self.cooling_line_len_range = self.config["cooling_lines"]["length_range"]
        self.cooling_line_distribution = self.config["cooling_lines"].get("distribution", "uniform")

        # 5. 散热口温度参数
        self.cooling_temp_cfg = self.config["cooling_temperature"]
        self.cooling_temp_min = self.cooling_temp_cfg["min"]
        self.cooling_temp_max = self.cooling_temp_cfg["max"]
        self.cooling_temp_distribution = self.cooling_temp_cfg.get("distribution", "uniform")
        self.cooling_temp_rand_func = self._get_rand_func(
            dist_type=self.cooling_temp_distribution,
            range_min=self.cooling_temp_min,
            range_max=self.cooling_temp_max,
            decimal_places=self.decimal_precision["cooling_temperature"]
        )

        # 6. 导热系数配置
        self.material_kappa_cfg = self.config["material_kappa"]
        if "fixed" in self.material_kappa_cfg and self.material_kappa_cfg["fixed"] is not None:
            self.kappa = float(self.material_kappa_cfg["fixed"])
            self.kappa_is_fixed = True
        else:
            self.kappa_min = self.material_kappa_cfg["min"]
            self.kappa_max = self.material_kappa_cfg["max"]
            self.kappa_distribution = self.material_kappa_cfg["distribution"]
            self.kappa_rand_func = self._get_rand_func(
                dist_type=self.kappa_distribution,
                range_min=self.kappa_min,
                range_max=self.kappa_max,
                decimal_places=self.decimal_precision["material_kappa"]
            )
            self.kappa_is_fixed = False

        # 7. 布局域与网格参数
        self.mesh_size = self.config["mesh_size"]
        self.num_samples = self.config["num_samples"]
        self.mesh_M = self.mesh_size[1]
        self.mesh_N = self.mesh_size[0]
        self.interpolate_res = self.mesh_size
        self.numerical_tolerance = self.config["numerical_tolerance"]

        domain_cfg = self.config["domain"]
        self.domain_min = domain_cfg["min"]
        self.domain_max = domain_cfg["max"]
        self.domain_step = domain_cfg["step"]
        self.candidate_domain_sizes = self._generate_candidate_domain_sizes()

        # 8. 存储与随机函数
        self.root_dir = self.config["save_root"]
        os.makedirs(self.root_dir, exist_ok=True)

        self.cooling_line_rand_func = self._get_rand_func(
            dist_type=self.cooling_line_distribution,
            range_min=self.cooling_line_len_range[0],
            range_max=self.cooling_line_len_range[1],
            decimal_places=self.decimal_precision["cooling_line_length"]
        )

        # 9. 断点续跑
        self.count = self._count_existing_samples()
        logger.info(f"检测到已生成 {self.count} 个样本，将从 {self.count + 1} 开始")

    # -------------------------- 配置加载与验证 --------------------------
    def _load_config(self, config_path: str = None) -> dict:
        if not config_path:
            raise ValueError("配置文件路径不能为空！")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在：{config_path}")
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            required_fields = ["domain", "material_kappa", "cooling_temperature", "component", "cooling_lines"]
            for field in required_fields:
                if field not in config:
                    raise KeyError(f"配置文件缺少核心字段：{field}")
            return config
        except yaml.YAMLError as e:
            raise ValueError(f"YAML格式错误：{str(e)}")
        except Exception as e:
            raise RuntimeError(f"加载配置失败：{str(e)}")

    def _init_default_precisions(self):
        defaults = {
            "cooling_temperature": 2,
            "material_kappa": 1,
            "cooling_line_length": 2,
            "component_dimensions": 3,
            "coordinates": 3
        }
        for key, default in defaults.items():
            if key not in self.decimal_precision:
                self.decimal_precision[key] = default
                logger.debug(f"使用默认小数精度 {key}: {default} 位")

    def _validate_component_num_config(self) -> None:
        if self.min_components > self.max_components:
            raise ValueError(f"min_components（{self.min_components}）> max_components（{self.max_components}）")
        if self.components_step <= 0:
            raise ValueError(f"步长必须为正数，当前：{self.components_step}")
        if self.samples_per_num <= 0:
            raise ValueError(f"每个数量的样本数必须为正数，当前：{self.samples_per_num}")
        if (self.max_components - self.min_components) % self.components_step != 0:
            raise ValueError(f"(max-min)不能被步长整除：{self.max_components - self.min_components} % {self.components_step}")

    def _validate_power_ranges(self) -> None:
        if not isinstance(self.power_ranges, list) or len(self.power_ranges) == 0:
            raise ValueError("power_ranges必须是至少一个区间的列表")
        total_weight = 0.0
        high_power_count = 0
        for r in self.power_ranges:
            required = ["min", "max", "step", "distribution", "weight"]
            for key in required:
                if key not in r:
                    raise KeyError(f"功率区间缺少参数：{key}")
            if r["min"] >= r["max"]:
                raise ValueError(f"功率区间错误：min >= max（{r['min']} >= {r['max']}）")
            if r["step"] <= 0:
                raise ValueError(f"功率步长必须为正：{r['step']}")
            if r["weight"] < 0:
                raise ValueError(f"权重不能为负：{r['weight']}")
            total_weight += r["weight"]
            if r.get("is_high_power", False):
                high_power_count += 1
        if total_weight < 1e-6:
            raise ValueError("功率区间权重总和不能为0")
        if high_power_count != 1:
            raise ValueError(f"必须且只能有一个高功率区间，当前：{high_power_count}个")

    # -------------------------- 功率区间处理 --------------------------
    def _init_power_range_funcs(self) -> List[Dict]:
        funcs = []
        for r in self.power_ranges:
            dist_type = r["distribution"]
            min_val = r["min"]
            max_val = r["max"]
            step = r["step"]
            options = None
            if dist_type == "discrete_uniform":
                # 1. 生成原始序列（可能有浮点误差）
                raw_options = np.arange(min_val, max_val + step, step)
                # 2. 强制四舍五入到配置的小数位数（power_values: 2）
                decimal_places = self.decimal_precision["power_values"]  # 此处取到2
                options = [round(val, decimal_places) for val in raw_options]
                # 3. 去重（避免四舍五入后出现重复值，如5.0500001和5.0499999都变成5.05）
                options = list(sorted(set(options)))
                if not options:
                    raise ValueError(f"离散功率区间生成空列表：{min_val}-{max_val}")
            func = self._get_rand_func(
                dist_type=dist_type,
                range_min=min_val,
                range_max=max_val,
                decimal_places=decimal_places,
                options=options
            )
            funcs.append({
                "func": func,
                "weight": r["weight"],
                "range_info": f"[{min_val}-{max_val}W, {dist_type}]"
            })
        return funcs

    def _get_high_power_range_idx(self) -> int:
        for idx, r in enumerate(self.power_ranges):
            if r.get("is_high_power", False):
                return idx
        raise RuntimeError("未找到高功率区间（配置错误）")

    def _get_low_power_range_indices(self) -> List[int]:
        return [idx for idx, r in enumerate(self.power_ranges) if not r.get("is_high_power", False)]

    def _distribute_counts(self, total: int, weights: List[float]) -> List[int]:
        if not weights or total == 0:
            return [0] * len(weights) if weights else []
        counts = [int(round(total * w)) for w in weights]
        diff = total - sum(counts)
        if diff != 0:
            max_weight_idx = weights.index(max(weights))
            counts[max_weight_idx] += diff
        counts = [max(0, c) for c in counts]
        final_diff = total - sum(counts)
        if final_diff != 0:
            for i in range(abs(final_diff)):
                counts[i % len(counts)] += 1 if final_diff > 0 else -1
                counts[i % len(counts)] = max(0, counts[i % len(counts)])
        return counts

    # -------------------------- 元件生成 --------------------------
    def _generate_components(self, num_components: int) -> list:
        components = []
        if self.force_power_proportion:
            high_power_weight = self.power_ranges[self.high_power_range_idx]["weight"]
            num_high = int(round(num_components * high_power_weight))
            num_high = max(0, min(num_high, num_components))
            num_low = num_components - num_high
            logger.debug(f"强制功率比例：高功率{num_high}个，低功率{num_low}个")

            if self.low_power_range_indices:
                low_weights = [self.power_ranges[idx]["weight"] for idx in self.low_power_range_indices]
                low_weights = [w / sum(low_weights) for w in low_weights] if sum(low_weights) > 0 else []
                low_counts = self._distribute_counts(num_low, low_weights)
            else:
                low_counts = []

            current_id = 0
            for low_idx, count in zip(self.low_power_range_indices, low_counts):
                for _ in range(count):
                    components.append(self._generate_component(current_id, force_range_idx=low_idx))
                    current_id += 1

            for i in range(current_id, num_components):
                components.append(self._generate_component(i, force_range_idx=self.high_power_range_idx))
        else:
            components = [self._generate_component(i) for i in range(num_components)]

        if len(components) != num_components:
            raise RuntimeError(f"元件生成数量错误：目标{num_components}，实际{len(components)}")
        return components

    def _generate_component(self, comp_id: int, force_range_idx: int = None) -> dict:
        shape = random.choices(self.shapes, weights=self.shape_probs)[0]
        params = {"id": comp_id, "shape": shape}
        precision = self.decimal_precision["component_dimensions"]

        if shape == "rect":
            params["width"] = self._get_rand_func(
                dist_type=self.component_distribution,
                range_min=self.config["component"]["rect"]["width"][0],
                range_max=self.config["component"]["rect"]["width"][1],
                decimal_places=precision
            )()
            params["height"] = self._get_rand_func(
                dist_type=self.component_distribution,
                range_min=self.config["component"]["rect"]["height"][0],
                range_max=self.config["component"]["rect"]["height"][1],
                decimal_places=precision
            )()
        elif shape == "circle":
            params["radius"] = self._get_rand_func(
                dist_type=self.component_distribution,
                range_min=self.config["component"]["circle"]["radius"][0],
                range_max=self.config["component"]["circle"]["radius"][1],
                decimal_places=precision
            )()
        elif shape == "capsule":
            while True:
                length = self._get_rand_func(
                    dist_type=self.component_distribution,
                    range_min=self.config["component"]["capsule"]["length"][0],
                    range_max=self.config["component"]["capsule"]["length"][1],
                    decimal_places=precision
                )()
                width = self._get_rand_func(
                    dist_type=self.component_distribution,
                    range_min=self.config["component"]["capsule"]["width"][0],
                    range_max=self.config["component"]["capsule"]["width"][1],
                    decimal_places=precision
                )()
                if length > width:
                    params["length"] = length
                    params["width"] = width
                    params["rotation"] = random.choice([0, 90])
                    break
                logger.debug(f"胶囊{comp_id}尺寸无效（长度≤宽度），重新生成")

        if force_range_idx is not None:
            if 0 <= force_range_idx < len(self.power_range_funcs):
                chosen_range = self.power_range_funcs[force_range_idx]
            else:
                raise ValueError(f"无效的功率区间索引：{force_range_idx}")
        else:
            all_weights = [rf["weight"] for rf in self.power_range_funcs]
            chosen_range = random.choices(self.power_range_funcs, weights=all_weights, k=1)[0]

        params["total_power"] = chosen_range["func"]()
        params["area"] = self._calculate_component_area(params)
        if params["area"] < 1e-8:
            raise ValueError(f"元件{comp_id}面积过小：{params['area']}")
        params["power"] = params["total_power"] / params["area"]
        return params

    # -------------------------- 布局域与散热线生成 --------------------------
    def _generate_area_ratio_options(self) -> List[float]:
        options = []
        current = self.area_ratio_range[0]
        max_val = self.area_ratio_range[1]
        step = self.area_ratio_step
        while current <= max_val + 1e-8:
            options.append(round(current, 3))
            current += step
        return options

    def _generate_candidate_domain_sizes(self) -> List[float]:
        candidates = np.arange(self.domain_min, self.domain_max + self.domain_step / 2, self.domain_step).round(3)
        candidates = [float(x) for x in candidates.tolist()]
        candidates = list(sorted(set(candidates)))
        if not candidates:
            raise ValueError("未生成有效布局域尺寸")
        return candidates

    def _get_matched_domain_size(self, total_component_area: float) -> float:
        ratio = random.choice(self.area_ratio_options)
        theoretical_side = np.sqrt(total_component_area / ratio)
        candidate_arr = np.array(self.candidate_domain_sizes)
        diff = np.abs(candidate_arr - theoretical_side)
        matched_side = candidate_arr[np.argmin(diff)]
        matched_area = matched_side **2

        if matched_area < total_component_area:
            matched_side = max(self.candidate_domain_sizes)
            matched_area = matched_side** 2
            if matched_area < total_component_area:
                raise RuntimeError(f"元件总面积过大，无法匹配布局域：{total_component_area} > {matched_area}")
            logger.warning(f"布局域尺寸调整为最大值：{matched_side}m")
        return float(matched_side)

    def _generate_cooling_lines(self, layout_domain: Tuple[float, float]) -> List[Dict]:
        cooling_lines = []
        domain_x, domain_y = layout_domain
        num_lines = random.randint(self.min_lines, self.max_lines)
        attempts = 0
        coord_precision = self.decimal_precision["coordinates"]

        while len(cooling_lines) < num_lines and attempts < self.cooling_max_attempts:
            attempts += 1
            edge = random.choice(self.cooling_edges)
            line_len = self.cooling_line_rand_func()

            if edge in ["bottom", "top"]:
                if line_len > domain_x:
                    continue
                x_start = random.uniform(0, domain_x - line_len)
                x_end = x_start + line_len
                y_pos = 0.0 if edge == "bottom" else domain_y
                endpoints = [(round(x_start, coord_precision), round(y_pos, coord_precision)),
                             (round(x_end, coord_precision), round(y_pos, coord_precision))]
            else:
                if line_len > domain_y:
                    continue
                y_start = random.uniform(0, domain_y - line_len)
                y_end = y_start + line_len
                x_pos = 0.0 if edge == "left" else domain_x
                endpoints = [(round(x_pos, coord_precision), round(y_start, coord_precision)),
                             (round(x_pos, coord_precision), round(y_end, coord_precision))]

            new_line = {"edge": edge, "endpoints": endpoints, "length": line_len}
            if not self._check_line_overlap(new_line, cooling_lines):
                cooling_lines.append(new_line)

        if len(cooling_lines) != num_lines:
            raise RuntimeError(f"生成散热线失败：目标{num_lines}条，实际{len(cooling_lines)}条")
        return cooling_lines
    
    def _generate_cooling_lines_fix(self, layout_domain: Tuple[float, float]) -> List[Dict]:
        """生成固定位置的两条散热线：left边中心和top边中心，长度为边长的20%"""
        cooling_lines = []
        domain_x, domain_y = layout_domain
        coord_precision = self.decimal_precision["coordinates"]
        
        # 第一条：left边中心位置的竖直散热线
        left_length = domain_y * 0.2  # 长度为Y边长的20%
        left_y_center = domain_y / 2  # Y方向中心位置
        left_y_start = left_y_center - left_length / 2  # 起点
        left_y_end = left_y_center + left_length / 2    # 终点
        
        left_line = {
            "edge": "left",
            "endpoints": [
                (round(0.0, coord_precision), round(left_y_start, coord_precision)),
                (round(0.0, coord_precision), round(left_y_end, coord_precision))
            ],
            "length": round(left_length, coord_precision)
        }
        cooling_lines.append(left_line)
        
        # 第二条：top边中心位置的水平散热线
        top_length = domain_x * 0.2   # 长度为X边长的20%
        top_x_center = domain_x / 2   # X方向中心位置
        top_x_start = top_x_center - top_length / 2   # 起点
        top_x_end = top_x_center + top_length / 2     # 终点
        
        top_line = {
            "edge": "top",
            "endpoints": [
                (round(top_x_start, coord_precision), round(domain_y, coord_precision)),
                (round(top_x_end, coord_precision), round(domain_y, coord_precision))
            ],
            "length": round(top_length, coord_precision)
        }
        cooling_lines.append(top_line)
        
        return cooling_lines

    # -------------------------- 辅助方法 --------------------------
    def _calculate_component_area(self, component: Dict) -> float:
        shape = component["shape"]
        if shape == "rect":
            return component["width"] * component["height"]
        elif shape == "circle":
            return np.pi * (component["radius"] **2)
        elif shape == "capsule":
            radius = component["width"] / 2
            rect_len = component["length"] - component["width"]
            return (rect_len * component["width"]) + (np.pi * radius** 2)
        else:
            raise ValueError(f"不支持的形状：{shape}")

    def _calculate_total_component_area(self, components: List[Dict]) -> float:
        return sum(self._calculate_component_area(comp) for comp in components)

    def _get_current_component_num(self, sample_idx: int) -> int:
        global_position = sample_idx
        seq_index = global_position // self.samples_per_num
        cycle_index = seq_index % self.cycle_length
        return self.min_components + cycle_index * self.components_step

    def _get_rand_func(self, dist_type: str, range_min: float, range_max: float, decimal_places: int = 4,
                       options: List[float] = None) -> callable:
        if dist_type == "uniform":
            return lambda: round(random.uniform(range_min, range_max), decimal_places)
        elif dist_type == "normal":
            mean = (range_min + range_max) / 2
            std = (range_max - range_min) / 6
            return lambda: round(np.clip(np.random.normal(mean, std), range_min, range_max), decimal_places)
        elif dist_type == "truncated_normal":
            mean = (range_min + range_max) / 2
            std = (range_max - range_min) / 6
            a = (range_min - mean) / std
            b = (range_max - mean) / std
            rv = truncnorm(a, b, loc=mean, scale=std)
            return lambda: round(rv.rvs(1)[0], decimal_places)
        elif dist_type == "discrete_uniform":
            if not options:
                raise ValueError("离散均匀分布需要options参数")
            return lambda: random.choice(options)
        else:
            raise ValueError(f"不支持的分布类型：{dist_type}")

    def _check_line_overlap(self, new_line: Dict, existing_lines: List[Dict]) -> bool:
        if not existing_lines:
            return False
        new_geom = LineString(new_line["endpoints"])
        for line in existing_lines:
            existing_geom = LineString(line["endpoints"])
            if new_geom.distance(existing_geom) < self.overlap_thresh:
                return True
        return False

    def _count_existing_samples(self) -> int:
        if not os.path.exists(self.root_dir):
            return 0
        sample_pattern = re.compile(r"^sample_(\d{4})$")
        existing_ids = []
        for item in os.listdir(self.root_dir):
            item_path = os.path.join(self.root_dir, item)
            if os.path.isdir(item_path):
                match = sample_pattern.match(item)
                if match:
                    try:
                        existing_ids.append(int(match.group(1)))
                    except ValueError:
                        continue
        return len(set(existing_ids))

    def _convert_to_jsonable(self, data: Any) -> Any:
        if isinstance(data, (np.float32, np.float64)):
            return float(data)  # 直接转float，保留所有精度（不再截断到3位）
        elif isinstance(data, np.integer):
            return int(data)
        elif isinstance(data, np.ndarray):
            return [self._convert_to_jsonable(v) for v in data.tolist()]
        elif isinstance(data, dict):
            return {k: self._convert_to_jsonable(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return type(data)(self._convert_to_jsonable(v) for v in data)
        return data

    # -------------------------- 样本生成与保存 --------------------------
    def generate_source_matrix(
            self,
            components: List[Dict],
            mesh_size: Tuple[int, int],
            layout_domain: Tuple[float, float],
            tolerance: float = 1e-8
    ) -> np.ndarray:
        tolerance = float(tolerance)
        mesh_N, mesh_M = mesh_size
        domain_width, domain_height = layout_domain
        source_matrix = np.zeros((mesh_N, mesh_M), dtype=np.float64)

        x_phys = np.linspace(0, domain_width, mesh_M)
        y_phys = np.linspace(0, domain_height, mesh_N)
        X_phys, Y_phys = np.meshgrid(x_phys, y_phys, indexing='xy')

        for comp in components:
            comp_id = comp["id"]
            shape = comp["shape"]
            cx = float(comp["center"][0])
            cy = float(comp["center"][1])
            power = float(comp["power"])

            if shape == "rect":
                w = float(comp["width"])
                h = float(comp["height"])
                mask = (X_phys >= cx - w / 2 + tolerance) & (X_phys <= cx + w / 2 - tolerance) & \
                       (Y_phys >= cy - h / 2 + tolerance) & (Y_phys <= cy + h / 2 - tolerance)
            elif shape == "circle":
                r = float(comp["radius"])
                mask = (X_phys - cx) **2 + (Y_phys - cy)** 2 <= r **2 + tolerance
            elif shape == "capsule":
                length = float(comp["length"])
                width = float(comp["width"])
                rotation = int(comp.get("rotation", 0))
                radius = width / 2
                rect_len = length - width

                if rotation == 0:
                    rect_mask = (X_phys >= cx - rect_len / 2 + tolerance) & (X_phys <= cx + rect_len / 2 - tolerance) & \
                                (Y_phys >= cy - radius + tolerance) & (Y_phys <= cy + radius - tolerance)
                    left_circle_mask = (X_phys <= cx - rect_len / 2 + tolerance) & \
                                       ((X_phys - (cx - rect_len / 2))** 2 + (Y_phys - cy) **2 <= radius** 2 + tolerance)
                    right_circle_mask = (X_phys >= cx + rect_len / 2 - tolerance) & \
                                        ((X_phys - (cx + rect_len / 2)) **2 + (Y_phys - cy)** 2 <= radius **2 + tolerance)
                    mask = rect_mask | left_circle_mask | right_circle_mask
                elif rotation == 90:
                    rect_mask = (X_phys >= cx - radius + tolerance) & (X_phys <= cx + radius - tolerance) & \
                                (Y_phys >= cy - rect_len / 2 + tolerance) & (Y_phys <= cy + rect_len / 2 - tolerance)
                    bottom_circle_mask = (Y_phys <= cy - rect_len / 2 + tolerance) & \
                                         ((X_phys - cx)** 2 + (Y_phys - (cy - rect_len / 2)) **2 <= radius** 2 + tolerance)
                    top_circle_mask = (Y_phys >= cy + rect_len / 2 - tolerance) & \
                                      ((X_phys - cx) **2 + (Y_phys - (cy + rect_len / 2))** 2 <= radius **2 + tolerance)
                    mask = rect_mask | bottom_circle_mask | top_circle_mask
                else:
                    raise ValueError(f"不支持的旋转角度：{rotation}°")
            else:
                raise ValueError(f"不支持的形状：{shape}")

            source_matrix[mask] = power
        source_matrix[source_matrix < 0] = 0
        return source_matrix

    def _save_single_sample(self, sample_idx: int, data: Dict, layout_domain: Tuple[float, float],
                            temp: float, kappa: float) -> None:
        sample_num = sample_idx + 1
        sample_dir = os.path.join(self.root_dir, f"sample_{sample_num:04d}")
        os.makedirs(sample_dir, exist_ok=True)

        integrated_info = {
            "layout_domain": layout_domain,
            "boundary_temperature": temp,
            "material_kappa": kappa,
            "component_count": len(data["components"]),
            "components": data["components"],
            "cooling_lines": data["cooling_lines"],
            "units": {
                "length": "meter (m)",
                "temperature": "Kelvin (K)",
                "total_power": "Watt (W)",
                "heat_flux": "Watt per square meter (W/m²)",
                "thermal_conductivity": "Watt per meter Kelvin (W/(m·K))"
            }
        }
        with open(os.path.join(sample_dir, "sample_info.json"), "w", encoding="utf-8") as f:
            json.dump(integrated_info, f, indent=2, ensure_ascii=False)

        np.save(os.path.join(sample_dir, "heat_source.npy"), data["heat_source"].astype(np.float32))
        np.save(os.path.join(sample_dir, "temperature.npy"), data["temperature"].astype(np.float32))
        np.save(os.path.join(sample_dir, "sdf.npy"), data["sdf"].astype(np.float32))
        np.save(os.path.join(sample_dir, "cooling_sdf.npy"), data["cooling_sdf"].astype(np.float32))
        plot_cooling_sdf(
                sdf_matrix=data["cooling_sdf"],
                x_range=data["x_range"],
                y_range=data["y_range"],
                save_path=os.path.join(sample_dir, "cooling_sdf.png")
            )
        plot_layout(
            components=data["components"],
            layout_domain=layout_domain,
            mesh_size=self.mesh_size,
            save_path=os.path.join(sample_dir, "layout.png")
        )
        plot_heat_source(
            source_matrix=data["heat_source"],
            layout_domain=layout_domain,
            cooling_lines=data["cooling_lines"],
            save_path=os.path.join(sample_dir, "heat_source.png")
        )
        plot_temperature_field(
            temp_matrix=data["temperature"],
            x_range=data["x_range"],
            y_range=data["y_range"],
            save_path=os.path.join(sample_dir, "temperature.png")
        )
        plot_sdf(
            sdf_matrix=data["sdf"],
            x_range=data["x_range"],
            y_range=data["y_range"],
            save_path=os.path.join(sample_dir, "sdf.png")
        )

    def generate_batch(self) -> None:
        for sample_idx in range(self.count, self.num_samples):
            sample_num = sample_idx + 1
            try:
                cooling_temp = self.cooling_temp_rand_func()
                kappa = self.kappa if self.kappa_is_fixed else self.kappa_rand_func()
                current_component_num = self._get_current_component_num(sample_idx)
                logger.info(
                    f"生成样本 {sample_num}/{self.num_samples}，"
                    f"元件数量：{current_component_num}，"
                    f"散热口温度：{cooling_temp}K，"
                    f"导热系数：{kappa} W/(m·K)"
                )

                components = self._generate_components(current_component_num)
                total_area = self._calculate_total_component_area(components)
                logger.debug(f"生成{len(components)}个元件，总面积：{total_area:.4f}m²")

                domain_side = self._get_matched_domain_size(total_area)
                layout_domain = (domain_side, domain_side)
                logger.info(f"匹配布局域：{layout_domain}（元件占比{total_area / (domain_side** 2):.2%}）")

                seq_ls = SeqLS(layout_domain, self.mesh_size)
                placed_components = seq_ls.layout_sampling(
                    components=components,
                    max_sampling_attempts=self.layout_attempts
                )
                if len(placed_components) != current_component_num:
                    logger.warning(f"样本 {sample_num} 布局不完整，跳过")
                    continue

                coord_precision = self.decimal_precision["coordinates"]
                for comp in placed_components:
                    if isinstance(comp["center"], np.ndarray):
                        comp["center"] = tuple(round(float(c), coord_precision) for c in comp["center"].tolist())
                    else:
                        comp["center"] = tuple(round(float(c), coord_precision) for c in comp["center"])
                    if comp["shape"] == "rect":
                        comp["width"] = float(comp["width"])
                        comp["height"] = float(comp["height"])
                    elif comp["shape"] == "circle":
                        comp["radius"] = float(comp["radius"])
                    elif comp["shape"] == "capsule":
                        comp["length"] = float(comp["length"])
                        comp["width"] = float(comp["width"])
                        comp["rotation"] = int(comp["rotation"])
                    comp["total_power"] = float(comp["total_power"])
                    comp["power"] = float(comp["power"])

                cooling_lines = self._generate_cooling_lines_fix(layout_domain)

                temp_solver = TemperatureFieldSolver(
                    layout_domain=layout_domain,
                    mesh_size=self.mesh_size,
                    u0=cooling_temp,
                    tolerance=float(self.numerical_tolerance),
                    kappa=kappa
                )
                bcs = [line["endpoints"] for line in cooling_lines]
                temp_solver.set_boundary_conditions(bcs)

                heat_sources = []
                for comp in placed_components:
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

                _ = temp_solver.generate_source_matrix(heat_sources)
                u_sol, V = temp_solver.solve()
                dof_coords = V.tabulate_dof_coordinates()
                x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
                solution_values = u_sol.x.array

                x_range = (np.min(x_dof), np.max(x_dof))
                y_range = (np.min(y_dof), np.max(y_dof))
                x_step, y_step = layout_domain[0] / self.mesh_M, layout_domain[1] / self.mesh_N
                x_grid = np.linspace(x_step / 2, layout_domain[0] - x_step / 2, self.mesh_M)
                y_grid = np.linspace(y_step / 2, layout_domain[1] - y_step / 2, self.mesh_N)
                X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')

                temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
                temp_grid[np.isnan(temp_grid)] = cooling_temp

                F_grid = self.generate_source_matrix(
                    components=placed_components,
                    mesh_size=self.mesh_size,
                    layout_domain=layout_domain,
                    tolerance=self.numerical_tolerance
                )
                sdf = compute_sdf(placed_components, X_grid, Y_grid)
                cooling_sdf = compute_cooling_sdf(cooling_lines, X_grid, Y_grid)

                sample_data = {
                    "components": self._convert_to_jsonable(placed_components),
                    "cooling_lines": self._convert_to_jsonable(cooling_lines),
                    "heat_source": F_grid,
                    "temperature": temp_grid,
                    "sdf": sdf,
                    "cooling_sdf": cooling_sdf,  # 替换原cooling_mask
                    "x_range": x_range,
                    "y_range": y_range
                }
                self._save_single_sample(
                    sample_idx, sample_data, layout_domain,
                    cooling_temp, kappa
                )

                logger.info(f"样本 {sample_num} 生成完成")

            except Exception as e:
                logger.error(f"样本 {sample_num} 生成失败: {str(e)}", exc_info=True)
                continue

        logger.info(f"所有样本生成完成！\n单个样本路径: {self.root_dir}/sample_XXXX\n")


if __name__ == "__main__":
    generator = DataGenerator(config_path="config_0925.yaml")
    generator.generate_batch()