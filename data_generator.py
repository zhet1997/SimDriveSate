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

# 添加温度控制 确保温度场最高温在400K 完整版代码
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

        # 从配置中获取功率比例（90%低功率，10%高功率）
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

        # 9. 断点续跑
        self.count = self._count_existing_samples()
        logger.info(f"检测到已生成 {self.count} 个样本，将从 {self.count + 1} 开始")

        # 10. 温度控制参数
        self.target_max_temp = 400.0  # 目标最高温度400K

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
            "power_values": 2,
            "power_values_continuous": 2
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
            raise ValueError(
                f"(max-min)不能被步长整除：{self.max_components - self.min_components} % {self.components_step}")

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
                # 1. 生成原始序列
                raw_options = np.arange(min_val, max_val + step, step)
                # 2. 强制四舍五入到配置的小数位数
                decimal_places = self.decimal_precision["power_values"]
                options = [round(val, decimal_places) for val in raw_options]
                # 3. 去重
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
    def _generate_components(self, num_components: int, P_total_max: float) -> list:
        """生成指定数量的元件，按总功率上限分配功率"""
        # 1. 确定高低功率元件数量
        num_high = max(1, int(round(num_components * self.high_power_ratio)))  # 至少1个高功率元件
        num_low = num_components - num_high
        logger.debug(f"强制功率比例：高功率{num_high}个，低功率{num_low}个")

        # 2. 先生成所有元件的形状、尺寸、面积（无功率）
        components = []
        for i in range(num_components):
            comp = self._generate_component_shape_only(i)
            components.append(comp)

        # 3. 计算总元件面积和面积占比
        total_comp_area = sum(comp["area"] for comp in components)
        if total_comp_area < 1e-8:
            raise RuntimeError("元件总面积过小")

        # 4. 分配高功率元件功率
        high_power_comps = components[:num_high]
        high_area_ratio = [comp["area"] / total_comp_area for comp in high_power_comps]

        for i, comp in enumerate(high_power_comps):
            # 高功率元件的功率上限 = 总功率上限 × 面积占比 × 波动系数（0.8-1.0）
            P_i_max = P_total_max * high_area_ratio[i] * random.uniform(0.8, 1.0)
            comp["total_power"] = self._generate_component_power(
                comp, P_i_max, is_high_power=True
            )
            comp["power"] = comp["total_power"] / comp["area"]

        # 5. 分配低功率元件功率
        low_power_comps = components[num_high:]
        low_area_ratio = [comp["area"] / total_comp_area for comp in low_power_comps]

        for i, comp in enumerate(low_power_comps):
            P_i_max = P_total_max * low_area_ratio[i] * random.uniform(0.8, 1.0)
            comp["total_power"] = self._generate_component_power(
                comp, P_i_max, is_high_power=False
            )
            comp["power"] = comp["total_power"] / comp["area"]

        # 日志输出功率范围，验证是否符合区间
        high_powers = [comp["total_power"] for comp in high_power_comps]
        low_powers = [comp["total_power"] for comp in low_power_comps]
        logger.debug(
            f"高功率元件功率范围：{min(high_powers):.2f}-{max(high_powers):.2f}W "
            f"(应在{self.power_ranges[self.high_power_range_idx]['min']}-{self.power_ranges[self.high_power_range_idx]['max']}W内)"
        )
        logger.debug(
            f"低功率元件功率范围：{min(low_powers):.2f}-{max(low_powers):.2f}W "
            f"(应在{self.power_ranges[self.low_power_range_indices[0]]['min']}-{self.power_ranges[self.low_power_range_indices[0]]['max']}W内)"
        )
        logger.debug(f"总功率：{sum(high_powers) + sum(low_powers):.2f}W (上限：{P_total_max:.2f}W)")

        if len(components) != num_components:
            raise RuntimeError(f"元件生成数量错误：目标{num_components}，实际{len(components)}")
        return components

    def _generate_component_shape_only(self, comp_id: int) -> dict:
        """仅生成元件的形状、尺寸和面积，不生成功率"""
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

        # 计算面积
        params["area"] = self._calculate_component_area(params)
        return params

    def _generate_component_power(self, comp: dict, P_i_max: float, is_high_power: bool) -> float:
        """生成元件功率，确保在配置区间内且不超过功率上限（优化：取消WARN+下限随机化）"""
        # 1. 确定当前元件的功率区间（高/低功率）
        if is_high_power:
            range_cfg = self.power_ranges[self.high_power_range_idx]
        else:
            range_cfg = self.power_ranges[self.low_power_range_indices[0]]

        min_p = range_cfg["min"]
        max_p = range_cfg["max"]
        step = range_cfg["step"]  # 兼容用户配置的步长（如0.01）
        power_precision = self.decimal_precision["power_values"]  # 功率小数精度（如2位）

        # 2. 生成该区间内的候选功率（离散值，按用户步长）
        num_steps = int((max_p - min_p) / step) + 1
        candidate_powers = [round(min_p + i * step, power_precision) for i in range(num_steps)]

        # 3. 从候选功率中选择 ≤ P_i_max 的值
        valid_powers = [p for p in candidate_powers if p <= P_i_max]

        if not valid_powers:
            # 需求1：取消WARN警告，改为DEBUG（仅调试时可见，不干扰正常日志）
            logger.debug(
                f"元件{comp['id']}功率上限{P_i_max:.2f}W低于区间最小值{min_p}W，"
                f"从{min_p:.2f}W-{min_p + 1.0:.2f}W随机选择"
            )
            # 需求2：下限功率随机化（min_p 到 min_p+1.0 之间，按用户步长生成候选值）
            # 例：min_p=5.0 → 5.00,5.01,...,6.00（步长0.01，共101个值）
            lower_candidates = np.arange(
                start=min_p,
                stop=min_p + 1.0 + step,  # +step确保包含min_p+1.0
                step=step
            )
            # 处理精度，避免浮点数误差（如5.0000001）
            lower_candidates = [round(p, power_precision) for p in lower_candidates]
            # 确保候选值不超过min_p+1.0
            lower_candidates = [p for p in lower_candidates if p <= min_p + 1.0]
            # 随机选择一个（彻底避免固定下限）
            return random.choice(lower_candidates)
        else:
            # 有有效功率时，正常随机选择（保持原有多样性）
            return random.choice(valid_powers)
    # def _generate_component_power(self, comp: dict, P_i_max: float, is_high_power: bool) -> float:
    #     """生成元件功率，确保在配置区间内且不超过功率上限"""
    #     # 1. 确定当前元件的功率区间
    #     if is_high_power:
    #         range_cfg = self.power_ranges[self.high_power_range_idx]
    #     else:
    #         range_cfg = self.power_ranges[self.low_power_range_indices[0]]
    #
    #     min_p = range_cfg["min"]
    #     max_p = range_cfg["max"]
    #     step = range_cfg["step"]
    #
    #     # 2. 生成该区间内的候选功率（离散值）
    #     num_steps = int((max_p - min_p) / step) + 1
    #     candidate_powers = [round(min_p + i * step, self.decimal_precision["power_values"])
    #                         for i in range(num_steps)]
    #
    #     # 3. 从候选功率中选择 ≤ P_i_max 的值
    #     valid_powers = [p for p in candidate_powers if p <= P_i_max]
    #
    #     if not valid_powers:
    #         # 极端情况：取区间最小值
    #         logger.warning(f"元件{comp['id']}功率上限{P_i_max:.2f}W低于区间最小值{min_p}W，取区间下限")
    #         return min_p
    #     else:
    #         # 从有效功率中随机选择（保证多样性）
    #         return random.choice(valid_powers)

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
        candidates = np.arange(self.domain_min, self.domain_max + self.domain_step / 2, self.domain_step).round(6)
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
                                       ((X_phys - (cx - rect_len / 2)) ** 2 + (
                                                   Y_phys - cy) ** 2 <= radius ** 2 + tolerance)
                    right_circle_mask = (X_phys >= cx + rect_len / 2 - tolerance) & \
                                        ((X_phys - (cx + rect_len / 2)) ** 2 + (
                                                    Y_phys - cy) ** 2 <= radius ** 2 + tolerance)
                    mask = rect_mask | left_circle_mask | right_circle_mask
                elif rotation == 90:
                    rect_mask = (X_phys >= cx - radius + tolerance) & (X_phys <= cx + radius - tolerance) & \
                                (Y_phys >= cy - rect_len / 2 + tolerance) & (Y_phys <= cy + rect_len / 2 - tolerance)
                    bottom_circle_mask = (Y_phys <= cy - rect_len / 2 + tolerance) & \
                                         ((X_phys - cx) ** 2 + (
                                                     Y_phys - (cy - rect_len / 2)) ** 2 <= radius ** 2 + tolerance)
                    top_circle_mask = (Y_phys >= cy + rect_len / 2 - tolerance) & \
                                      ((X_phys - cx) ** 2 + (
                                                  Y_phys - (cy + rect_len / 2)) ** 2 <= radius ** 2 + tolerance)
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

                # 先生成元件形状和尺寸（用于计算总功率上限）
                temp_components = [self._generate_component_shape_only(i) for i in range(current_component_num)]
                total_area = self._calculate_total_component_area(temp_components)
                logger.debug(f"元件总面积：{total_area:.4f}m²")

                # 确定布局域尺寸
                domain_side = self._get_matched_domain_size(total_area)
                layout_domain = (domain_side, domain_side)
                logger.info(f"匹配布局域：{layout_domain}（元件占比{total_area / (domain_side ** 2):.2%}）")

                # 生成散热线（用于计算散热条件评分）
                cooling_lines = self._generate_cooling_lines_fix(layout_domain)

                # -------------------------- 修改后的总功率上限计算逻辑 --------------------------
                # 1. 计算基础总功率上限（优化特征长度+提高安全系数）
                A = domain_side * domain_side  # 布局域面积（m²）
                # 优化特征长度：用布局域对角线的一半（更符合二维散热实际），替代原有的“布局域边长”
                L = domain_side * np.sqrt(2) / 2  # 特征长度 = 对角线/2 ≈ 0.707*domain_side
                # 计算温度差（目标最高温 - 散热口温度）
                temp_diff = self.target_max_temp - cooling_temp
                # 基础总功率上限（安全系数从0.9提高到1.0）
                base_P_total_max = kappa * A * temp_diff / L
                base_P_total_max *= 1.0  # 安全系数：1.0（保留必要余量，不再过度压缩）

                # 2. 基于散热条件的动态调整（提高上限+优化权重）
                # 散热线评分（0~1）：散热线数量越多，评分越高
                cooling_score = len(cooling_lines) / self.max_lines if self.max_lines > 0 else 0
                # 导热系数评分（0~1）：导热系数越高，评分越高
                kappa_score = 1.0 if self.kappa_is_fixed else (kappa - self.kappa_min) / (
                            self.kappa_max - self.kappa_min)
                # 调整系数：权重侧重散热线（0.7），上限从1.2提高到1.5（范围：0.8~1.5）
                adjust_coeff = 0.8 + 0.7 * (cooling_score * 0.7 + kappa_score * 0.3)
                # 限制调整系数的上限为1.5，避免功率过高
                adjust_coeff = min(adjust_coeff, 1.5)
                # 计算初步总功率上限
                P_total_max = base_P_total_max * adjust_coeff

                # 3. 优化最小总功率约束（区分高/低功率元件）
                num_high = max(1, int(round(current_component_num * self.high_power_ratio)))  # 高功率元件数量
                num_low = current_component_num - num_high  # 低功率元件数量
                # 最小总功率 = 高功率元件最小总功率（每个30W） + 低功率元件最小总功率（每个5W）
                min_total_power = num_high * 30.0 + num_low * 5.0
                # 确保总功率上限不低于最小总功率
                P_total_max = max(P_total_max, min_total_power)

                # 4. 额外：基于温度余量动态提高功率上限（温差大时多分配功率）
                # 温度余量 = 目标最高温 - 散热口温度 - 50K（预留50K安全余量）
                temp_margin = temp_diff - 50.0
                if temp_margin > 0:
                    # 温差越大，可额外提高功率上限（最多提高20%）
                    margin_coeff = 1.0 + min(temp_margin / 100.0, 0.2)  # 范围：1.0~1.2
                    P_total_max *= margin_coeff

                logger.debug(
                    f"总功率上限：{P_total_max:.2f}W（基础值：{base_P_total_max:.2f}W，"
                    f"调整系数：{adjust_coeff:.2f}，温度余量系数：{margin_coeff if 'margin_coeff' in locals() else 1.0:.2f}）"
                )
                # -------------------------- 修改结束 --------------------------
                # # 计算总功率上限 P_total_max
                # A = domain_side * domain_side  # 布局域面积
                # L = domain_side  # 特征长度
                # # 简化热模型计算基础总功率上限
                # base_P_total_max = kappa * A * (self.target_max_temp - cooling_temp) / L
                # # 加入安全系数0.9，避免公式误差导致超温
                # # base_P_total_max *= 0.9
                #
                # # 基于散热条件调整总功率上限
                # cooling_score = len(cooling_lines) / self.max_lines if self.max_lines > 0 else 0
                # kappa_score = 1.0 if self.kappa_is_fixed else (kappa - self.kappa_min) / (
                #             self.kappa_max - self.kappa_min)
                # adjust_coeff = 0.8 + 0.4 * (cooling_score * 0.5 + kappa_score * 0.5)
                # P_total_max = base_P_total_max * adjust_coeff
                # # 确保最小总功率
                # P_total_max = max(P_total_max, current_component_num * 5.0)  # 每个元件至少5W
                # logger.debug(
                #     f"总功率上限：{P_total_max:.2f}W（基础值：{base_P_total_max:.2f}W，调整系数：{adjust_coeff:.2f}）")

                # 按总功率上限生成元件（包含功率）
                components = self._generate_components(current_component_num, P_total_max)

                # 布局元件
                seq_ls = SeqLS(layout_domain, self.mesh_size)
                placed_components = seq_ls.layout_sampling(
                    components=components,
                    max_sampling_attempts=self.layout_attempts
                )
                if len(placed_components) != current_component_num:
                    logger.warning(f"样本 {sample_num} 布局不完整，跳过")
                    continue

                # 处理元件坐标精度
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

                # 求解温度场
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

                # 检查并调整温度
                T_max_actual = np.max(temp_grid)
                max_temp_exceeded = T_max_actual > self.target_max_temp

                if max_temp_exceeded:
                    logger.warning(
                        f"样本{sample_num}初始最高温度{T_max_actual:.2f}K超过目标值{self.target_max_temp}K，进行调整")
                    # 改为3次调整
                    for adjust_round in range(5):
                        # 1. 计算超温比例和调整系数（基础逻辑不变）
                        over_temp_ratio = (T_max_actual - self.target_max_temp) / self.target_max_temp
                        # 超温越多，总功率降幅越大（最高降30%，最低降5%）
                        reduce_coeff = max(0.7, 0.95 - over_temp_ratio * 2)
                        logger.debug(
                            f"调整第{adjust_round + 1}次：超温比例{over_temp_ratio:.1%}，"
                            f"总功率调整系数{reduce_coeff:.2f}（需降低{(1 - reduce_coeff):.1%}）"
                        )

                        # 2. 计算需要降低的总功率
                        total_P_old = sum(comp["total_power"] for comp in placed_components)
                        total_P_new = total_P_old * reduce_coeff
                        total_reduce = total_P_old - total_P_new  # 需降低的总功率值

                        # 3. 核心改进：优先降低高热密度元件的功率
                        if total_reduce > 0:
                            # 3.1 计算各元件的热密度（功率/面积），并排序
                            comp_with_density = []
                            for comp in placed_components:
                                density = comp["power"]  # 热密度 = 功率/面积（已在comp中存储）
                                comp_with_density.append({
                                    "comp": comp,
                                    "density": density,
                                    "original_power": comp["total_power"]
                                })
                            # 按热密度降序排序（高热密度元件优先调整）
                            comp_with_density.sort(key=lambda x: x["density"], reverse=True)

                            # 3.2 优先从高热密度元件中扣减功率
                            remaining_reduce = total_reduce
                            # 前30%高热密度元件承担60%的降幅（保留层次感的关键）
                            high_density_count = max(1, int(len(comp_with_density) * 0.3))
                            high_density_quota = total_reduce * 0.6

                            # 处理高热密度元件
                            for i in range(high_density_count):
                                if remaining_reduce <= 0:
                                    break
                                item = comp_with_density[i]
                                comp = item["comp"]
                                original_power = item["original_power"]

                                # 单个高热密度元件最多降20%功率（避免降得过多失去层次）
                                max_reduce = original_power * 0.2
                                # 本次实际降多少（不超过剩余配额）
                                actual_reduce = min(max_reduce, remaining_reduce, high_density_quota)

                                new_power = original_power - actual_reduce
                                remaining_reduce -= actual_reduce
                                high_density_quota -= actual_reduce

                                # 更新元件功率（临时值，后续还要检查区间）
                                comp["total_power"] = new_power

                            # 3.3 剩余降幅由所有元件按面积比例承担
                            if remaining_reduce > 0:
                                total_comp_area = sum(comp["area"] for comp in placed_components)
                                for item in comp_with_density:
                                    if remaining_reduce <= 0:
                                        break
                                    comp = item["comp"]
                                    original_power = item["original_power"]
                                    # 按面积比例分配剩余降幅
                                    ratio = comp["area"] / total_comp_area
                                    proportional_reduce = ratio * remaining_reduce
                                    # 单个元件最多再降10%（避免过度调整）
                                    max_reduce = original_power * 0.1
                                    actual_reduce = min(proportional_reduce, max_reduce, remaining_reduce)

                                    new_power = comp["total_power"] - actual_reduce
                                    remaining_reduce -= actual_reduce

                                    # 更新元件功率（临时值）
                                    comp["total_power"] = new_power

                        # 4. 确保功率在区间内+步长+小数位数（关键约束）
                        for comp in placed_components:
                            # 确定功率区间
                            if comp in placed_components[:int(len(placed_components) * self.high_power_ratio)]:
                                range_cfg = self.power_ranges[self.high_power_range_idx]
                            else:
                                range_cfg = self.power_ranges[self.low_power_range_indices[0]]

                            # 约束1：在区间内
                            new_power = max(range_cfg["min"], min(comp["total_power"], range_cfg["max"]))
                            # 约束2：步长整数倍
                            new_power = round(new_power / range_cfg["step"]) * range_cfg["step"]
                            # 约束3：固定小数位数（如2位）
                            new_power = round(new_power, self.decimal_precision["power_values"])

                            # 最终更新
                            comp["total_power"] = new_power
                            comp["power"] = new_power / comp["area"]

                        # 5. 后续步骤：更新热源矩阵→重新求解温度场（保持不变）
                        heat_sources = []
                        for comp in placed_components:
                            src = {
                                "shape": comp["shape"],
                                "center": comp["center"],
                                "power": comp["power"],
                                "total_power": comp["total_power"]
                            }
                            # 补充形状参数（保持不变）
                            if comp["shape"] == "rect":
                                src["width"], src["height"] = comp["width"], comp["height"]
                            elif comp["shape"] == "circle":
                                src["radius"] = comp["radius"]
                            elif comp["shape"] == "capsule":
                                src["length"], src["width"] = comp["length"], comp["width"]
                                src["rotation"] = comp["rotation"]
                            heat_sources.append(src)

                        # 重新求解温度场（保持不变）
                        temp_solver = TemperatureFieldSolver(
                            layout_domain=layout_domain,
                            mesh_size=self.mesh_size,
                            u0=cooling_temp,
                            tolerance=float(self.numerical_tolerance),
                            kappa=kappa
                        )
                        temp_solver.set_boundary_conditions(bcs)
                        temp_solver.generate_source_matrix(heat_sources)
                        u_sol, V = temp_solver.solve()

                        # 重新计算温度网格（保持不变）
                        dof_coords = V.tabulate_dof_coordinates()
                        x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
                        solution_values = u_sol.x.array
                        temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
                        temp_grid[np.isnan(temp_grid)] = cooling_temp

                        # 检查调整后温度
                        T_max_actual = np.max(temp_grid)
                        if T_max_actual <= self.target_max_temp:
                            logger.info(f"调整后最高温度{T_max_actual:.2f}K，符合要求")
                            break

                    # 调整次数改为3次
                    if T_max_actual > self.target_max_temp:
                        logger.error(f"经过5次调整后，最高温度仍为{T_max_actual:.2f}K，超过目标值，放弃该样本")
                        continue
                    # for adjust_round in range(3):
                    #     # 1. 计算超温比例，确定调整系数
                    #     over_temp_ratio = (T_max_actual - self.target_max_temp) / self.target_max_temp
                    #     reduce_coeff = max(0.7, 0.95 - over_temp_ratio * 2)  # 超温越多，降功率越多
                    #     logger.debug(
                    #         f"调整第{adjust_round + 1}次：超温比例{over_temp_ratio:.1%}，功率调整系数{reduce_coeff:.2f}"
                    #     )
                    #
                    #     # 2. 重新分配功率（原有逻辑不变，但需后续同步到热源）
                    #     total_P_old = sum(comp["total_power"] for comp in placed_components)
                    #     total_P_new = total_P_old * reduce_coeff
                    #     total_comp_area = sum(comp["area"] for comp in placed_components)
                    #
                    #     # 遍历元件更新功率（关键：确保placed_components的功率已更新）
                    #     for comp in placed_components:
                    #         ratio = comp["area"] / total_comp_area
                    #         new_power = ratio * total_P_new
                    #
                    #         # 确定当前元件的功率区间
                    #         if comp in placed_components[:int(len(placed_components) * self.high_power_ratio)]:
                    #             range_cfg = self.power_ranges[self.high_power_range_idx]
                    #         else:
                    #             range_cfg = self.power_ranges[self.low_power_range_indices[0]]
                    #
                    #         # 确保功率在区间内，并按步长四舍五入
                    #         new_power = max(range_cfg["min"], min(new_power, range_cfg["max"]))
                    #         new_power = round(new_power / range_cfg["step"]) * range_cfg["step"]
                    #         # 3. 关键修复：按配置的小数位数强制四舍五入（如保留两位小数）
                    #         new_power = round(new_power, self.decimal_precision["power_values"])
                    #         # 更新元件功率（关键：这一步是基础）
                    #         comp["total_power"] = new_power
                    #         comp["power"] = new_power / comp["area"]
                    #
                    #     # 3. 关键修复：更新heat_sources的功率（之前漏了这步！）
                    #     heat_sources = []  # 重新生成heat_sources，用新功率
                    #     for comp in placed_components:
                    #         src = {
                    #             "shape": comp["shape"],
                    #             "center": comp["center"],
                    #             "power": comp["power"],  # 用更新后的功率
                    #             "total_power": comp["total_power"]  # 用更新后的总功率
                    #         }
                    #         if comp["shape"] == "rect":
                    #             src["width"], src["height"] = comp["width"], comp["height"]
                    #         elif comp["shape"] == "circle":
                    #             src["radius"] = comp["radius"]
                    #         elif comp["shape"] == "capsule":
                    #             src["length"], src["width"] = comp["length"], comp["width"]
                    #             src["rotation"] = comp["rotation"]
                    #         heat_sources.append(src)
                    #
                    #     # 4. 用新的heat_sources重新生成热源矩阵并求解温度场（之前用的是旧heat_sources！）
                    #     temp_solver = TemperatureFieldSolver(
                    #         layout_domain=layout_domain,
                    #         mesh_size=self.mesh_size,
                    #         u0=cooling_temp,
                    #         tolerance=float(self.numerical_tolerance),
                    #         kappa=kappa
                    #     )
                    #     temp_solver.set_boundary_conditions(bcs)
                    #     # 基于新heat_sources生成热源矩阵（关键修复）
                    #     temp_solver.generate_source_matrix(heat_sources)
                    #     # 重新求解温度场
                    #     u_sol, V = temp_solver.solve()
                    #
                    #     # 5. 重新插值得到新的温度网格
                    #     dof_coords = V.tabulate_dof_coordinates()
                    #     x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
                    #     solution_values = u_sol.x.array
                    #     temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
                    #     temp_grid[np.isnan(temp_grid)] = cooling_temp
                    #
                    #     # 6. 检查调整后的温度
                    #     T_max_actual = np.max(temp_grid)
                    #     if T_max_actual <= self.target_max_temp:
                    #         logger.info(f"调整后最高温度{T_max_actual:.2f}K，符合要求")
                    #         break
                    #
                    # if T_max_actual > self.target_max_temp:
                    #     logger.error(f"经过3次调整后，最高温度仍为{T_max_actual:.2f}K，超过目标值，放弃该样本")
                    #     continue

                # 生成其他必要数据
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
                    "cooling_sdf": cooling_sdf,
                    "x_range": x_range,
                    "y_range": y_range
                }
                self._save_single_sample(
                    sample_idx, sample_data, layout_domain,
                    cooling_temp, kappa
                )

                logger.info(f"样本 {sample_num} 生成完成，最高温度：{np.max(temp_grid):.2f}K")

            except Exception as e:
                logger.error(f"样本 {sample_num} 生成失败: {str(e)}", exc_info=True)
                continue

        logger.info(f"所有样本生成完成！\n单个样本路径: {self.root_dir}/sample_XXXX\n")


if __name__ == "__main__":
    generator = DataGenerator(config_path="config_0925.yaml")
    generator.generate_batch()
