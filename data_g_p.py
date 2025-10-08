import os
import yaml
import random
import numpy as np
import json
import logging
import sys
import re
import functools
import signal
from typing import List, Dict, Tuple, Any
from scipy.interpolate import griddata
from shapely.geometry import LineString
from scipy.stats import truncnorm
import multiprocessing
from multiprocessing import Pool
from logging.handlers import RotatingFileHandler
import fcntl  # 用于日志文件锁，避免多进程日志冲突


# -------------------------- 1. 全局信号处理：捕获SIGTERM，优雅退出并输出日志 --------------------------
def handle_sigterm(signum, frame):
    """捕获SIGTERM信号（程序被强制终止），输出日志后退出"""
    logger = logging.getLogger()
    logger.error(f"捕获到信号 {signum}（SIGTERM），程序将优雅退出")
    # 释放PETSc/MPI资源（如果已初始化）
    try:
        from mpi4py import MPI
        if MPI.Is_initialized():
            MPI.Finalize()
    except ImportError:
        pass
    sys.exit(1)

# 注册信号处理函数
signal.signal(signal.SIGTERM, handle_sigterm)


# -------------------------- 2. 全局随机函数（解决pickle序列化问题） --------------------------
def uniform_rand(range_min, range_max, decimal_places):
    return round(random.uniform(range_min, range_max), decimal_places)

def normal_rand(range_min, range_max, decimal_places):
    mean = (range_min + range_max) / 2
    std = (range_max - range_min) / 6
    return round(np.clip(np.random.normal(mean, std), range_min, range_max), decimal_places)

def truncated_normal_rand(range_min, range_max, decimal_places):
    mean = (range_min + range_max) / 2
    std = (range_max - range_min) / 6
    a = (range_min - mean) / std
    b = (range_max - mean) / std
    rv = truncnorm(a, b, loc=mean, scale=std)
    return round(rv.rvs(1)[0], decimal_places)

def discrete_uniform_rand(options):
    if not options:
        raise ValueError("离散均匀分布需要options参数")
    return random.choice(options)


# -------------------------- 3. 导入外部依赖 --------------------------
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)

from SeqLS import SeqLS  # 布局算法
from test_fenicsx_solver_new import TemperatureFieldSolver  # 温度场求解器
from utils import plot_sdf, plot_temperature_field, plot_layout, compute_sdf, plot_heat_source, \
    compute_cooling_mask, compute_cooling_sdf, plot_cooling_sdf  # 可视化函数


# -------------------------- 4. 自定义日志处理器：解决多进程日志冲突 --------------------------
class LockedRotatingFileHandler(RotatingFileHandler):
    """带文件锁的日志处理器，避免多进程日志写入混乱"""
    def emit(self, record):
        try:
            # 加文件锁
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)
            super().emit(record)
        finally:
            # 释放文件锁
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)


# -------------------------- 5. 核心类：DataGenerator --------------------------
class DataGenerator:
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)

        # 加载小数精度配置
        self.decimal_precision = self.config.get("decimal_precision", {})
        self._init_default_precisions()

        # 1. 元件数量循环配置
        self.component_num_cfg = self.config["component"]["num_components_range"]
        self.min_components = self.component_num_cfg["min"]
        self.max_components = self.component_num_cfg["max"]
        self.components_step = self.component_num_cfg["step"]
        self.samples_per_num = self.component_num_cfg["samples_per_num"]

        self.cycle_length = (self.max_components - self.min_components) // self.components_step + 1
        self.samples_per_cycle = self.cycle_length * self.samples_per_num
        self._validate_component_num_config()

        # 2. 功率区间配置
        self.power_ranges = self.config["component"]["power_ranges"]
        self._validate_power_ranges()
        self.power_range_funcs = self._init_power_range_funcs()
        self.force_power_proportion = self.config["component"].get("force_power_proportion", False)
        self.high_power_range_idx = self._get_high_power_range_idx()
        self.low_power_range_indices = self._get_low_power_range_indices()
        self.high_power_ratio = self.power_ranges[self.high_power_range_idx]["weight"]
        self.low_power_ratio = 1.0 - self.high_power_ratio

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

        # 9. 断点续跑（仅主进程计算）
        self.count = self._count_existing_samples()
        if multiprocessing.current_process().name == "MainProcess":
            logging.info(f"检测到已生成 {self.count} 个样本，将从 {self.count + 1} 开始")
            logging.info(
                f"元件数量周期：{self.min_components}→...→{self.max_components}（共{self.cycle_length}个数量），"
                f"每个数量生成{self.samples_per_num}个样本，每个周期共{self.samples_per_cycle}个样本"
            )

        # 温度控制核心参数（目标最高温400K）
        self.target_max_temp = 400.0

        # MPI隔离：每个子进程独立初始化MPI
        self.mpi_initialized = False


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
            "coordinates": 3,
            "power_values": 2
        }
        for key, default in defaults.items():
            if key not in self.decimal_precision:
                self.decimal_precision[key] = default
                logging.debug(f"使用默认小数精度 {key}: {default} 位")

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
                raw_options = np.arange(min_val, max_val + step, step)
                decimal_places = self.decimal_precision["power_values"]
                options = [round(val, decimal_places) for val in raw_options]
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
            logging.debug(f"强制功率比例：高功率{num_high}个，低功率{num_low}个")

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
                logging.debug(f"胶囊{comp_id}尺寸无效（长度≤宽度），重新生成")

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

    # 调整元件功率辅助方法
    def _adjust_component_power(self, comp: Dict, is_high_power: bool, target_power: float) -> float:
        """调整元件功率，确保在配置区间内+步长+小数精度"""
        if is_high_power:
            range_cfg = self.power_ranges[self.high_power_range_idx]
        else:
            range_cfg = self.power_ranges[self.low_power_range_indices[0]]

        # 1. 确保在区间内
        adjusted_p = max(range_cfg["min"], min(target_power, range_cfg["max"]))
        # 2. 按步长对齐
        adjusted_p = round(adjusted_p / range_cfg["step"]) * range_cfg["step"]
        # 3. 固定小数位数
        adjusted_p = round(adjusted_p, self.decimal_precision["power_values"])
        return adjusted_p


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
        matched_area = matched_side ** 2

        if matched_area < total_component_area:
            matched_side = max(self.candidate_domain_sizes)
            matched_area = matched_side ** 2
            if matched_area < total_component_area:
                raise RuntimeError(f"元件总面积过大，无法匹配布局域：{total_component_area} > {matched_area}")
            logging.warning(f"布局域尺寸调整为最大值：{matched_side}m")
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


    # -------------------------- 辅助方法 --------------------------
    def _calculate_component_area(self, component: Dict) -> float:
        shape = component["shape"]
        if shape == "rect":
            return component["width"] * component["height"]
        elif shape == "circle":
            return np.pi * (component["radius"] ** 2)
        elif shape == "capsule":
            radius = component["width"] / 2
            rect_len = component["length"] - component["width"]
            return (rect_len * component["width"]) + (np.pi * radius ** 2)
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
            return functools.partial(uniform_rand, range_min, range_max, decimal_places)
        elif dist_type == "normal":
            return functools.partial(normal_rand, range_min, range_max, decimal_places)
        elif dist_type == "truncated_normal":
            return functools.partial(truncated_normal_rand, range_min, range_max, decimal_places)
        elif dist_type == "discrete_uniform":
            return functools.partial(discrete_uniform_rand, options)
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
            return float(data)
        elif isinstance(data, np.integer):
            return int(data)
        elif isinstance(data, np.ndarray):
            return [self._convert_to_jsonable(v) for v in data.tolist()]
        elif isinstance(data, dict):
            return {k: self._convert_to_jsonable(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return type(data)(self._convert_to_jsonable(v) for v in data)
        return data

    # 计算总功率上限
    def _calculate_P_total_max(self, domain_side: float, cooling_temp: float, kappa: float,
                               cooling_lines: List[Dict], current_component_num: int) -> float:
        """基于散热条件计算总功率上限，确保最高温不超400K"""
        # 1. 基础热模型计算
        A = domain_side * domain_side  # 布局域面积
        L = domain_side * np.sqrt(2) / 2  # 特征长度（对角线/2）
        temp_diff = self.target_max_temp - cooling_temp  # 目标温差
        base_P = kappa * A * temp_diff / L * 1.0  # 安全系数1.0

        # 2. 基于散热线和导热系数调整
        cooling_score = len(cooling_lines) / self.max_lines if self.max_lines > 0 else 0
        kappa_score = 1.0 if self.kappa_is_fixed else (kappa - self.kappa_min) / (self.kappa_max - self.kappa_min)
        adjust_coeff = 0.8 + 0.7 * (cooling_score * 0.7 + kappa_score * 0.3)
        adjust_coeff = min(adjust_coeff, 1.5)

        # 3. 最小总功率约束（用真实的元件数量）
        num_high = max(1, int(round(current_component_num * self.high_power_ratio)))
        num_low = current_component_num - num_high
        min_P = num_high * 30.0 + num_low * 5.0

        # 4. 温度余量调整
        temp_margin = temp_diff - 50.0  # 预留50K安全余量
        margin_coeff = 1.0 + min(temp_margin / 100.0, 0.2) if temp_margin > 0 else 1.0

        # 最终总功率上限
        P_total_max = base_P * adjust_coeff * margin_coeff
        return max(P_total_max, min_P)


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
                mask = (X_phys - cx) ** 2 + (Y_phys - cy) ** 2 <= r ** 2 + tolerance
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
                                       ((X_phys - (cx - rect_len / 2)) ** 2 + (Y_phys - cy) ** 2 <= radius ** 2 + tolerance)
                    right_circle_mask = (X_phys >= cx + rect_len / 2 - tolerance) & \
                                        ((X_phys - (cx + rect_len / 2)) ** 2 + (Y_phys - cy) ** 2 <= radius ** 2 + tolerance)
                    mask = rect_mask | left_circle_mask | right_circle_mask
                elif rotation == 90:
                    rect_mask = (X_phys >= cx - radius + tolerance) & (X_phys <= cx + radius - tolerance) & \
                                (Y_phys >= cy - rect_len / 2 + tolerance) & (Y_phys <= cy + rect_len / 2 - tolerance)
                    bottom_circle_mask = (Y_phys <= cy - rect_len / 2 + tolerance) & \
                                         ((X_phys - cx) ** 2 + (Y_phys - (cy - rect_len / 2)) ** 2 <= radius ** 2 + tolerance)
                    top_circle_mask = (Y_phys >= cy + rect_len / 2 - tolerance) & \
                                      ((X_phys - cx) ** 2 + (Y_phys - (cy + rect_len / 2)) ** 2 <= radius ** 2 + tolerance)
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


    # -------------------------- 单个样本生成（核心） --------------------------
    def generate_single_sample(self, sample_idx: int) -> None:
        """单个样本生成逻辑：修复MPI冲突+日志输出+优雅退出"""
        # 初始化子进程日志
        logger = logging.getLogger()
        sample_num = sample_idx + 1

        try:
            # MPI隔离：每个子进程独立初始化MPI
            try:
                from mpi4py import MPI
                if not MPI.Is_initialized():
                    MPI.Init()
                    self.mpi_initialized = True
            except ImportError:
                pass

            # 1. 生成基础参数
            cooling_temp = self.cooling_temp_rand_func()
            kappa = self.kappa if self.kappa_is_fixed else self.kappa_rand_func()
            current_component_num = self._get_current_component_num(sample_idx)
            logger.info(
                f"生成样本 {sample_num}/{self.num_samples}，"
                f"元件数量：{current_component_num}，"
                f"散热口温度：{cooling_temp}K，"
                f"导热系数：{kappa} W/(m·K)"
            )
            sys.stdout.flush()  # 手动刷新输出

            # 2. 生成元件与布局域
            components = self._generate_components(current_component_num)
            total_area = self._calculate_total_component_area(components)
            logger.debug(f"生成{len(components)}个元件，总面积：{total_area:.4f}m²")
            domain_side = self._get_matched_domain_size(total_area)
            layout_domain = (domain_side, domain_side)
            logger.info(f"匹配布局域：{layout_domain}（元件占比{total_area / (domain_side**2):.2%}）")

            # 3. 生成散热线
            cooling_lines = self._generate_cooling_lines(layout_domain)

            # 4. 计算总功率上限
            P_total_max = self._calculate_P_total_max(
                domain_side=domain_side,
                cooling_temp=cooling_temp,
                kappa=kappa,
                cooling_lines=cooling_lines,
                current_component_num=current_component_num
            )
            num_high = max(1, int(round(current_component_num * self.high_power_ratio)))
            num_low = current_component_num - num_high
            min_P = num_high * 30.0 + num_low * 5.0
            P_total_max = max(P_total_max, min_P)
            logger.debug(f"总功率上限：{P_total_max:.2f}W（高功率{num_high}个，低功率{num_low}个）")

            # 调整元件功率至上限内
            current_total_P = sum(comp["total_power"] for comp in components)
            if current_total_P > P_total_max:
                scale_coeff = P_total_max / current_total_P
                for i, comp in enumerate(components):
                    is_high = i < num_high
                    target_P = comp["total_power"] * scale_coeff
                    comp["total_power"] = self._adjust_component_power(comp, is_high, target_P)
                    comp["power"] = comp["total_power"] / comp["area"]
                logger.debug(f"元件功率缩放：原总功率{current_total_P:.2f}W → 新总功率{sum(comp['total_power'] for comp in components):.2f}W")

            # 5. 元件布局
            seq_ls = SeqLS(layout_domain, self.mesh_size)
            placed_components = seq_ls.layout_sampling(
                components=components,
                max_sampling_attempts=self.layout_attempts
            )
            if len(placed_components) != current_component_num:
                logger.warning(f"样本 {sample_num} 布局不完整，跳过")
                return

            # 6. 处理元件坐标精度
            coord_precision = self.decimal_precision["coordinates"]
            for comp in placed_components:
                if isinstance(comp["center"], np.ndarray):
                    comp["center"] = tuple(round(float(c), coord_precision) for c in comp["center"].tolist())
                else:
                    comp["center"] = tuple(round(float(c), coord_precision) for c in comp["center"])
                comp["width"] = float(comp.get("width", 0.0))
                comp["height"] = float(comp.get("height", 0.0))
                comp["radius"] = float(comp.get("radius", 0.0))
                comp["length"] = float(comp.get("length", 0.0))
                comp["rotation"] = int(comp.get("rotation", 0))
                comp["total_power"] = float(comp["total_power"])
                comp["power"] = float(comp["power"])

            # 7. 求解温度场（资源释放：用try-finally确保销毁）
            temp_solver = None
            try:
                temp_solver = TemperatureFieldSolver(
                    layout_domain=layout_domain,
                    mesh_size=self.mesh_size,
                    u0=cooling_temp,
                    tolerance=float(self.numerical_tolerance),
                    kappa=kappa
                )
                bcs = [line["endpoints"] for line in cooling_lines]
                temp_solver.set_boundary_conditions(bcs)

                # 生成热源矩阵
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
            finally:
                # 释放温度求解器资源
                if temp_solver is not None:
                    del temp_solver

            # 8. 温度场插值
            x_range = (np.min(x_dof), np.max(x_dof))
            y_range = (np.min(y_dof), np.max(y_dof))
            x_step, y_step = layout_domain[0] / self.mesh_M, layout_domain[1] / self.mesh_N
            x_grid = np.linspace(x_step / 2, layout_domain[0] - x_step / 2, self.mesh_M)
            y_grid = np.linspace(y_step / 2, layout_domain[1] - y_step / 2, self.mesh_N)
            X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')
            temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
            temp_grid[np.isnan(temp_grid)] = cooling_temp

            # 9. 超温调整
            T_max_actual = np.max(temp_grid)
            if T_max_actual > self.target_max_temp:
                logger.warning(
                    f"样本{sample_num}初始最高温{T_max_actual:.2f}K > 目标{self.target_max_temp}K，开始调整"
                )
                adjust_success = False
                for adjust_round in range(5):
                    # 计算调整系数
                    over_temp_ratio = (T_max_actual - self.target_max_temp) / self.target_max_temp
                    reduce_coeff = max(0.7, 0.95 - over_temp_ratio * 2)
                    logger.debug(
                        f"调整第{adjust_round+1}次：超温比例{over_temp_ratio:.1%}，功率降低系数{reduce_coeff:.2f}"
                    )

                    # 计算需降低的总功率
                    current_total_P = sum(comp["total_power"] for comp in placed_components)
                    target_total_P = current_total_P * reduce_coeff
                    total_reduce = current_total_P - target_total_P

                    # 优先降低高热密度元件功率
                    if total_reduce > 0:
                        comp_with_density = [
                            {"comp": c, "density": c["power"], "orig_P": c["total_power"], "is_high": i < num_high}
                            for i, c in enumerate(placed_components)
                        ]
                        comp_with_density.sort(key=lambda x: x["density"], reverse=True)

                        high_density_count = max(1, int(len(comp_with_density) * 0.3))
                        high_quota = total_reduce * 0.6
                        remaining_reduce = total_reduce

                        # 调整高热密度元件
                        for i in range(high_density_count):
                            if remaining_reduce <= 0:
                                break
                            item = comp_with_density[i]
                            max_reduce = item["orig_P"] * 0.2
                            actual_reduce = min(max_reduce, remaining_reduce, high_quota)
                            target_P = item["comp"]["total_power"] - actual_reduce
                            item["comp"]["total_power"] = self._adjust_component_power(
                                item["comp"], item["is_high"], target_P
                            )
                            item["comp"]["power"] = item["comp"]["total_power"] / item["comp"]["area"]
                            remaining_reduce -= actual_reduce
                            high_quota -= actual_reduce

                        # 剩余降幅按面积分配
                        if remaining_reduce > 0:
                            total_comp_area = sum(c["area"] for c in placed_components)
                            for item in comp_with_density:
                                if remaining_reduce <= 0:
                                    break
                                area_ratio = item["comp"]["area"] / total_comp_area
                                prop_reduce = area_ratio * remaining_reduce
                                max_reduce = item["orig_P"] * 0.1
                                actual_reduce = min(prop_reduce, max_reduce, remaining_reduce)
                                target_P = item["comp"]["total_power"] - actual_reduce
                                item["comp"]["total_power"] = self._adjust_component_power(
                                    item["comp"], item["is_high"], target_P
                                )
                                item["comp"]["power"] = item["comp"]["total_power"] / item["comp"]["area"]
                                remaining_reduce -= actual_reduce

                    # 重新求解温度场
                    updated_temp_solver = None
                    try:
                        updated_temp_solver = TemperatureFieldSolver(
                            layout_domain=layout_domain,
                            mesh_size=self.mesh_size,
                            u0=cooling_temp,
                            tolerance=float(self.numerical_tolerance),
                            kappa=kappa
                        )
                        updated_temp_solver.set_boundary_conditions(bcs)
                        updated_heat_sources = []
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
                            updated_heat_sources.append(src)
                        updated_temp_solver.generate_source_matrix(updated_heat_sources)
                        u_sol, V = updated_temp_solver.solve()
                        dof_coords = V.tabulate_dof_coordinates()
                        solution_values = u_sol.x.array
                        temp_grid = griddata(
                            (dof_coords[:, 0], dof_coords[:, 1]),
                            solution_values,
                            (X_grid, Y_grid),
                            method='cubic'
                        )
                        temp_grid[np.isnan(temp_grid)] = cooling_temp
                        T_max_actual = np.max(temp_grid)
                    finally:
                        del updated_temp_solver

                    # 检查是否符合要求
                    if T_max_actual <= self.target_max_temp:
                        logger.info(f"调整后最高温{T_max_actual:.2f}K，符合目标要求")
                        adjust_success = True
                        break

                if not adjust_success:
                    logger.error(
                        f"样本{sample_num}经过5次调整后，最高温仍为{T_max_actual:.2f}K > {self.target_max_temp}K，放弃"
                    )
                    return

            # 10. 生成SDF与热源矩阵
            F_grid = self.generate_source_matrix(
                components=placed_components,
                mesh_size=self.mesh_size,
                layout_domain=layout_domain,
                tolerance=self.numerical_tolerance
            )
            sdf = compute_sdf(placed_components, X_grid, Y_grid)
            cooling_sdf = compute_cooling_sdf(cooling_lines, X_grid, Y_grid)

            # 11. 保存样本
            sample_data = {
                "components": self._convert_to_jsonable(placed_components),
                "cooling_lines": self._convert_to_jsonable(cooling_lines),
                "heat_source": F_grid,
                "temperature": temp_grid,
                "sdf": sdf,
                "cooling_sdf": cooling_sdf,
                "x_range": x_range,
                "y_range": y_range
            }
            self._save_single_sample(
                sample_idx, sample_data, layout_domain,
                cooling_temp, kappa
            )
            logger.info(f"样本 {sample_num} 生成完成，最高温：{np.max(temp_grid):.2f}K")
            sys.stdout.flush()

        except Exception as e:
            logger.error(f"样本 {sample_num} 生成失败: {str(e)}", exc_info=True)
            sys.stderr.flush()
        finally:
            # 释放MPI资源
            try:
                from mpi4py import MPI
                if self.mpi_initialized and MPI.Is_initialized() and not MPI.Is_finalized():
                    MPI.Finalize()
            except ImportError:
                pass


# -------------------------- 主函数 --------------------------
def main():
    # 1. 初始化全局日志（行缓冲+文件锁+滚动日志）
    log_file = "data_generator.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(processName)s - %(levelname)s - %(message)s",
        handlers=[
            # 控制台输出（行缓冲）
            logging.StreamHandler(sys.stdout),
            # 文件输出（带锁+滚动）
            LockedRotatingFileHandler(
                log_file,
                maxBytes=1024 * 1024 * 10,  # 单个日志文件10MB
                backupCount=5  # 保留5个备份
            )
        ]
    )
    logger = logging.getLogger()
    # 启用日志自动刷新
    for handler in logger.handlers:
        handler.flush()

    # 2. 加载配置
    config_path = "config.yaml"
    try:
        generator = DataGenerator(config_path=config_path)
    except Exception as e:
        logger.error(f"初始化DataGenerator失败：{str(e)}", exc_info=True)
        sys.exit(1)

    # 3. 确定待生成样本索引
    need_process_indices = list(range(generator.count, generator.num_samples))
    if not need_process_indices:
        logger.info("无需要生成的样本，程序退出")
        sys.exit(0)

    # 4. 配置进程池
    process_num = min(multiprocessing.cpu_count() // 3, 32)  # 最大32进程
    logger.info(
        f"启动 {process_num} 个进程并行生成样本（CPU核心数：{multiprocessing.cpu_count()}，物理核心数：{multiprocessing.cpu_count()//2}）"
    )

    # 5. 启动进程池
    try:
        with Pool(processes=process_num) as pool:
            for _ in pool.imap_unordered(generator.generate_single_sample, need_process_indices):
                pass
        logger.info(f"所有样本生成完成！样本路径: {generator.root_dir}/sample_XXXX")
    except KeyboardInterrupt:
        logger.error("捕获到键盘中断（Ctrl+C），程序退出")
        sys.exit(1)
    except Exception as e:
        logger.error(f"进程池执行失败：{str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    # 解决多进程随机种子重复
    np.random.seed(None)
    random.seed(None)
    # 启动主函数
    main()
