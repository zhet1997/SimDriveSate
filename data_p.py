# import os
# import yaml
# import random
# import numpy as np
# import json
# import logging
# import sys
# import re
# import functools
# from typing import List, Dict, Tuple, Any
# from scipy.interpolate import griddata
# from shapely.geometry import LineString
# from scipy.stats import truncnorm
# import multiprocessing  # 导入并行库
# # 并行运行代码 只需修改config文件
# # -------------------------- 全局随机函数（解决pickle序列化问题） --------------------------
# # 所有随机生成逻辑移到全局，避免类内局部函数无法序列化
# def uniform_rand(range_min, range_max, decimal_places):
#     return round(random.uniform(range_min, range_max), decimal_places)
#
# def normal_rand(range_min, range_max, decimal_places):
#     mean = (range_min + range_max) / 2
#     std = (range_max - range_min) / 6
#     return round(np.clip(np.random.normal(mean, std), range_min, range_max), decimal_places)
#
# def truncated_normal_rand(range_min, range_max, decimal_places):
#     mean = (range_min + range_max) / 2
#     std = (range_max - range_min) / 6
#     a = (range_min - mean) / std
#     b = (range_max - mean) / std
#     rv = truncnorm(a, b, loc=mean, scale=std)
#     return round(rv.rvs(1)[0], decimal_places)
#
# def discrete_uniform_rand(options):
#     if not options:
#         raise ValueError("离散均匀分布需要options参数")
#     return random.choice(options)
#
# # 最新的完整版那代码9.12
# module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
# samply_dir = "/data/zxr/inr/SimDriveSate/layout"
# sys.path.append(module_dir)
# sys.path.append(samply_dir)
#
# from SeqLS import SeqLS  # 布局算法
# from test_fenicsx_solver_new import TemperatureFieldSolver  # 温度场求解器
# from utils import plot_sdf, plot_temperature_field, plot_layout, compute_sdf, plot_heat_source, \
#     compute_cooling_mask, compute_cooling_sdf, plot_cooling_sdf  # 可视化函数
#
#
# class DataGenerator:
#     def __init__(self, config_path: str = None):
#         self.config = self._load_config(config_path)
#
#         # 加载小数精度配置
#         self.decimal_precision = self.config.get("decimal_precision", {})
#         self._init_default_precisions()
#
#         # 1. 元件数量循环配置（核心）
#         self.component_num_cfg = self.config["component"]["num_components_range"]
#         self.min_components = self.component_num_cfg["min"]
#         self.max_components = self.component_num_cfg["max"]
#         self.components_step = self.component_num_cfg["step"]
#         self.samples_per_num = self.component_num_cfg["samples_per_num"]
#
#         self.cycle_length = (self.max_components - self.min_components) // self.components_step + 1
#         self.samples_per_cycle = self.cycle_length * self.samples_per_num
#         self._validate_component_num_config()
#
#         # 2. 功率区间配置（核心：动态识别高/低功率区间）
#         self.power_ranges = self.config["component"]["power_ranges"]
#         self._validate_power_ranges()
#         self.power_range_funcs = self._init_power_range_funcs()
#         self.force_power_proportion = self.config["component"].get("force_power_proportion", False)
#         self.high_power_range_idx = self._get_high_power_range_idx()
#         self.low_power_range_indices = self._get_low_power_range_indices()
#
#         # 3. 其他元件参数
#         self.layout_attempts = self.config["component"]["max_sampling_attempts"]
#         self.component_distribution = self.config["component"]["distribution"]
#         self.shapes = self.config["component"]["shapes"]
#         self.shape_probs = self.config["component"]["shape_probs"]
#         self.area_ratio_range = self.config["component"]["area_ratio_range"]
#         self.area_ratio_step = self.config["component"]["area_ratio_step"]
#         self.area_ratio_options = self._generate_area_ratio_options()
#
#         # 4. 散热线段参数
#         self.min_lines = self.config["cooling_lines"]["min_num"]
#         self.max_lines = self.config["cooling_lines"]["max_num"]
#         self.cooling_max_attempts = self.config["cooling_lines"]["max_attempts"]
#         self.cooling_edges = self.config["cooling_lines"]["edges"]
#         self.overlap_thresh = self.config["cooling_lines"]["overlap_threshold"]
#         self.cooling_line_len_range = self.config["cooling_lines"]["length_range"]
#         self.cooling_line_distribution = self.config["cooling_lines"].get("distribution", "uniform")
#
#         # 5. 散热口温度参数
#         self.cooling_temp_cfg = self.config["cooling_temperature"]
#         self.cooling_temp_min = self.cooling_temp_cfg["min"]
#         self.cooling_temp_max = self.cooling_temp_cfg["max"]
#         self.cooling_temp_distribution = self.cooling_temp_cfg.get("distribution", "uniform")
#         self.cooling_temp_rand_func = self._get_rand_func(
#             dist_type=self.cooling_temp_distribution,
#             range_min=self.cooling_temp_min,
#             range_max=self.cooling_temp_max,
#             decimal_places=self.decimal_precision["cooling_temperature"]
#         )
#
#         # 6. 导热系数配置
#         self.material_kappa_cfg = self.config["material_kappa"]
#         if "fixed" in self.material_kappa_cfg and self.material_kappa_cfg["fixed"] is not None:
#             self.kappa = float(self.material_kappa_cfg["fixed"])
#             self.kappa_is_fixed = True
#         else:
#             self.kappa_min = self.material_kappa_cfg["min"]
#             self.kappa_max = self.material_kappa_cfg["max"]
#             self.kappa_distribution = self.material_kappa_cfg["distribution"]
#             self.kappa_rand_func = self._get_rand_func(
#                 dist_type=self.kappa_distribution,
#                 range_min=self.kappa_min,
#                 range_max=self.kappa_max,
#                 decimal_places=self.decimal_precision["material_kappa"]
#             )
#             self.kappa_is_fixed = False
#
#         # 7. 布局域与网格参数
#         self.mesh_size = self.config["mesh_size"]
#         self.num_samples = self.config["num_samples"]
#         self.mesh_M = self.mesh_size[1]
#         self.mesh_N = self.mesh_size[0]
#         self.interpolate_res = self.mesh_size
#         self.numerical_tolerance = self.config["numerical_tolerance"]
#
#         domain_cfg = self.config["domain"]
#         self.domain_min = domain_cfg["min"]
#         self.domain_max = domain_cfg["max"]
#         self.domain_step = domain_cfg["step"]
#         self.candidate_domain_sizes = self._generate_candidate_domain_sizes()
#
#         # 8. 存储与随机函数
#         self.root_dir = self.config["save_root"]
#         os.makedirs(self.root_dir, exist_ok=True)
#
#         self.cooling_line_rand_func = self._get_rand_func(
#             dist_type=self.cooling_line_distribution,
#             range_min=self.cooling_line_len_range[0],
#             range_max=self.cooling_line_len_range[1],
#             decimal_places=self.decimal_precision["cooling_line_length"]
#         )
#
#         # 9. 断点续跑（仅主进程初始化时计算，并行任务不重复计算）
#         self.count = self._count_existing_samples()
#         if multiprocessing.current_process().name == "MainProcess":
#             logging.info(f"检测到已生成 {self.count} 个样本，将从 {self.count + 1} 开始")
#             logging.info(
#                 f"元件数量周期：{self.min_components}→...→{self.max_components}（共{self.cycle_length}个数量），"
#                 f"每个数量生成{self.samples_per_num}个样本，每个周期共{self.samples_per_cycle}个样本"
#             )
#
#     # -------------------------- 配置加载与验证 --------------------------
#     def _load_config(self, config_path: str = None) -> dict:
#         if not config_path:
#             raise ValueError("配置文件路径不能为空！")
#         if not os.path.exists(config_path):
#             raise FileNotFoundError(f"配置文件不存在：{config_path}")
#         try:
#             with open(config_path, "r", encoding="utf-8") as f:
#                 config = yaml.safe_load(f)
#             required_fields = ["domain", "material_kappa", "cooling_temperature", "component", "cooling_lines"]
#             for field in required_fields:
#                 if field not in config:
#                     raise KeyError(f"配置文件缺少核心字段：{field}")
#             return config
#         except yaml.YAMLError as e:
#             raise ValueError(f"YAML格式错误：{str(e)}")
#         except Exception as e:
#             raise RuntimeError(f"加载配置失败：{str(e)}")
#
#     def _init_default_precisions(self):
#         defaults = {
#             "cooling_temperature": 2,
#             "material_kappa": 1,
#             "cooling_line_length": 2,
#             "component_dimensions": 3,
#             "coordinates": 3,
#             "power_values": 2  # 补充power_values默认精度，避免后续报错
#         }
#         for key, default in defaults.items():
#             if key not in self.decimal_precision:
#                 self.decimal_precision[key] = default
#                 logging.debug(f"使用默认小数精度 {key}: {default} 位")
#
#     def _validate_component_num_config(self) -> None:
#         if self.min_components > self.max_components:
#             raise ValueError(f"min_components（{self.min_components}）> max_components（{self.max_components}）")
#         if self.components_step <= 0:
#             raise ValueError(f"步长必须为正数，当前：{self.components_step}")
#         if self.samples_per_num <= 0:
#             raise ValueError(f"每个数量的样本数必须为正数，当前：{self.samples_per_num}")
#         if (self.max_components - self.min_components) % self.components_step != 0:
#             raise ValueError(f"(max-min)不能被步长整除：{self.max_components - self.min_components} % {self.components_step}")
#
#     def _validate_power_ranges(self) -> None:
#         if not isinstance(self.power_ranges, list) or len(self.power_ranges) == 0:
#             raise ValueError("power_ranges必须是至少一个区间的列表")
#         total_weight = 0.0
#         high_power_count = 0
#         for r in self.power_ranges:
#             required = ["min", "max", "step", "distribution", "weight"]
#             for key in required:
#                 if key not in r:
#                     raise KeyError(f"功率区间缺少参数：{key}")
#             if r["min"] >= r["max"]:
#                 raise ValueError(f"功率区间错误：min >= max（{r['min']} >= {r['max']}）")
#             if r["step"] <= 0:
#                 raise ValueError(f"功率步长必须为正：{r['step']}")
#             if r["weight"] < 0:
#                 raise ValueError(f"权重不能为负：{r['weight']}")
#             total_weight += r["weight"]
#             if r.get("is_high_power", False):
#                 high_power_count += 1
#         if total_weight < 1e-6:
#             raise ValueError("功率区间权重总和不能为0")
#         if high_power_count != 1:
#             raise ValueError(f"必须且只能有一个高功率区间，当前：{high_power_count}个")
#
#     # -------------------------- 功率区间处理 --------------------------
#     def _init_power_range_funcs(self) -> List[Dict]:
#         funcs = []
#         for r in self.power_ranges:
#             dist_type = r["distribution"]
#             min_val = r["min"]
#             max_val = r["max"]
#             step = r["step"]
#             options = None
#             if dist_type == "discrete_uniform":
#                 raw_options = np.arange(min_val, max_val + step, step)
#                 decimal_places = self.decimal_precision["power_values"]
#                 options = [round(val, decimal_places) for val in raw_options]
#                 options = list(sorted(set(options)))
#                 if not options:
#                     raise ValueError(f"离散功率区间生成空列表：{min_val}-{max_val}")
#             # 调用全局随机函数，返回绑定参数的lambda（可pickle）
#             func = self._get_rand_func(
#                 dist_type=dist_type,
#                 range_min=min_val,
#                 range_max=max_val,
#                 decimal_places=decimal_places,
#                 options=options
#             )
#             funcs.append({
#                 "func": func,
#                 "weight": r["weight"],
#                 "range_info": f"[{min_val}-{max_val}W, {dist_type}]"
#             })
#         return funcs
#
#     def _get_high_power_range_idx(self) -> int:
#         for idx, r in enumerate(self.power_ranges):
#             if r.get("is_high_power", False):
#                 return idx
#         raise RuntimeError("未找到高功率区间（配置错误）")
#
#     def _get_low_power_range_indices(self) -> List[int]:
#         return [idx for idx, r in enumerate(self.power_ranges) if not r.get("is_high_power", False)]
#
#     def _distribute_counts(self, total: int, weights: List[float]) -> List[int]:
#         if not weights or total == 0:
#             return [0] * len(weights) if weights else []
#         counts = [int(round(total * w)) for w in weights]
#         diff = total - sum(counts)
#         if diff != 0:
#             max_weight_idx = weights.index(max(weights))
#             counts[max_weight_idx] += diff
#         counts = [max(0, c) for c in counts]
#         final_diff = total - sum(counts)
#         if final_diff != 0:
#             for i in range(abs(final_diff)):
#                 counts[i % len(counts)] += 1 if final_diff > 0 else -1
#                 counts[i % len(counts)] = max(0, counts[i % len(counts)])
#         return counts
#
#     # -------------------------- 元件生成 --------------------------
#     def _generate_components(self, num_components: int) -> list:
#         components = []
#         if self.force_power_proportion:
#             high_power_weight = self.power_ranges[self.high_power_range_idx]["weight"]
#             num_high = int(round(num_components * high_power_weight))
#             num_high = max(0, min(num_high, num_components))
#             num_low = num_components - num_high
#             logging.debug(f"强制功率比例：高功率{num_high}个，低功率{num_low}个")
#
#             if self.low_power_range_indices:
#                 low_weights = [self.power_ranges[idx]["weight"] for idx in self.low_power_range_indices]
#                 low_weights = [w / sum(low_weights) for w in low_weights] if sum(low_weights) > 0 else []
#                 low_counts = self._distribute_counts(num_low, low_weights)
#             else:
#                 low_counts = []
#
#             current_id = 0
#             for low_idx, count in zip(self.low_power_range_indices, low_counts):
#                 for _ in range(count):
#                     components.append(self._generate_component(current_id, force_range_idx=low_idx))
#                     current_id += 1
#
#             for i in range(current_id, num_components):
#                 components.append(self._generate_component(i, force_range_idx=self.high_power_range_idx))
#         else:
#             components = [self._generate_component(i) for i in range(num_components)]
#
#         if len(components) != num_components:
#             raise RuntimeError(f"元件生成数量错误：目标{num_components}，实际{len(components)}")
#         return components
#
#     def _generate_component(self, comp_id: int, force_range_idx: int = None) -> dict:
#         shape = random.choices(self.shapes, weights=self.shape_probs)[0]
#         params = {"id": comp_id, "shape": shape}
#         precision = self.decimal_precision["component_dimensions"]
#
#         if shape == "rect":
#             params["width"] = self._get_rand_func(
#                 dist_type=self.component_distribution,
#                 range_min=self.config["component"]["rect"]["width"][0],
#                 range_max=self.config["component"]["rect"]["width"][1],
#                 decimal_places=precision
#             )()
#             params["height"] = self._get_rand_func(
#                 dist_type=self.component_distribution,
#                 range_min=self.config["component"]["rect"]["height"][0],
#                 range_max=self.config["component"]["rect"]["height"][1],
#                 decimal_places=precision
#             )()
#         elif shape == "circle":
#             params["radius"] = self._get_rand_func(
#                 dist_type=self.component_distribution,
#                 range_min=self.config["component"]["circle"]["radius"][0],
#                 range_max=self.config["component"]["circle"]["radius"][1],
#                 decimal_places=precision
#             )()
#         elif shape == "capsule":
#             while True:
#                 length = self._get_rand_func(
#                     dist_type=self.component_distribution,
#                     range_min=self.config["component"]["capsule"]["length"][0],
#                     range_max=self.config["component"]["capsule"]["length"][1],
#                     decimal_places=precision
#                 )()
#                 width = self._get_rand_func(
#                     dist_type=self.component_distribution,
#                     range_min=self.config["component"]["capsule"]["width"][0],
#                     range_max=self.config["component"]["capsule"]["width"][1],
#                     decimal_places=precision
#                 )()
#                 if length > width:
#                     params["length"] = length
#                     params["width"] = width
#                     params["rotation"] = random.choice([0, 90])
#                     break
#                 logging.debug(f"胶囊{comp_id}尺寸无效（长度≤宽度），重新生成")
#
#         if force_range_idx is not None:
#             if 0 <= force_range_idx < len(self.power_range_funcs):
#                 chosen_range = self.power_range_funcs[force_range_idx]
#             else:
#                 raise ValueError(f"无效的功率区间索引：{force_range_idx}")
#         else:
#             all_weights = [rf["weight"] for rf in self.power_range_funcs]
#             chosen_range = random.choices(self.power_range_funcs, weights=all_weights, k=1)[0]
#
#         params["total_power"] = chosen_range["func"]()
#         params["area"] = self._calculate_component_area(params)
#         if params["area"] < 1e-8:
#             raise ValueError(f"元件{comp_id}面积过小：{params['area']}")
#         params["power"] = params["total_power"] / params["area"]
#         return params
#
#     # -------------------------- 布局域与散热线生成 --------------------------
#     def _generate_area_ratio_options(self) -> List[float]:
#         options = []
#         current = self.area_ratio_range[0]
#         max_val = self.area_ratio_range[1]
#         step = self.area_ratio_step
#         while current <= max_val + 1e-8:
#             options.append(round(current, 3))
#             current += step
#         return options
#
#     def _generate_candidate_domain_sizes(self) -> List[float]:
#         candidates = np.arange(self.domain_min, self.domain_max + self.domain_step / 2, self.domain_step).round(3)
#         candidates = [float(x) for x in candidates.tolist()]
#         candidates = list(sorted(set(candidates)))
#         if not candidates:
#             raise ValueError("未生成有效布局域尺寸")
#         return candidates
#
#     def _get_matched_domain_size(self, total_component_area: float) -> float:
#         ratio = random.choice(self.area_ratio_options)
#         theoretical_side = np.sqrt(total_component_area / ratio)
#         candidate_arr = np.array(self.candidate_domain_sizes)
#         diff = np.abs(candidate_arr - theoretical_side)
#         matched_side = candidate_arr[np.argmin(diff)]
#         matched_area = matched_side ** 2
#
#         if matched_area < total_component_area:
#             matched_side = max(self.candidate_domain_sizes)
#             matched_area = matched_side ** 2
#             if matched_area < total_component_area:
#                 raise RuntimeError(f"元件总面积过大，无法匹配布局域：{total_component_area} > {matched_area}")
#             logging.warning(f"布局域尺寸调整为最大值：{matched_side}m")
#         return float(matched_side)
#
#     def _generate_cooling_lines(self, layout_domain: Tuple[float, float]) -> List[Dict]:
#         cooling_lines = []
#         domain_x, domain_y = layout_domain
#         num_lines = random.randint(self.min_lines, self.max_lines)
#         attempts = 0
#         coord_precision = self.decimal_precision["coordinates"]
#
#         while len(cooling_lines) < num_lines and attempts < self.cooling_max_attempts:
#             attempts += 1
#             edge = random.choice(self.cooling_edges)
#             line_len = self.cooling_line_rand_func()
#
#             if edge in ["bottom", "top"]:
#                 if line_len > domain_x:
#                     continue
#                 x_start = random.uniform(0, domain_x - line_len)
#                 x_end = x_start + line_len
#                 y_pos = 0.0 if edge == "bottom" else domain_y
#                 endpoints = [(round(x_start, coord_precision), round(y_pos, coord_precision)),
#                              (round(x_end, coord_precision), round(y_pos, coord_precision))]
#             else:
#                 if line_len > domain_y:
#                     continue
#                 y_start = random.uniform(0, domain_y - line_len)
#                 y_end = y_start + line_len
#                 x_pos = 0.0 if edge == "left" else domain_x
#                 endpoints = [(round(x_pos, coord_precision), round(y_start, coord_precision)),
#                              (round(x_pos, coord_precision), round(y_end, coord_precision))]
#
#             new_line = {"edge": edge, "endpoints": endpoints, "length": line_len}
#             if not self._check_line_overlap(new_line, cooling_lines):
#                 cooling_lines.append(new_line)
#
#         if len(cooling_lines) != num_lines:
#             raise RuntimeError(f"生成散热线失败：目标{num_lines}条，实际{len(cooling_lines)}条")
#         return cooling_lines
#
#     # -------------------------- 辅助方法 --------------------------
#     def _calculate_component_area(self, component: Dict) -> float:
#         shape = component["shape"]
#         if shape == "rect":
#             return component["width"] * component["height"]
#         elif shape == "circle":
#             return np.pi * (component["radius"] ** 2)
#         elif shape == "capsule":
#             radius = component["width"] / 2
#             rect_len = component["length"] - component["width"]
#             return (rect_len * component["width"]) + (np.pi * radius ** 2)
#         else:
#             raise ValueError(f"不支持的形状：{shape}")
#
#     def _calculate_total_component_area(self, components: List[Dict]) -> float:
#         return sum(self._calculate_component_area(comp) for comp in components)
#
#     def _get_current_component_num(self, sample_idx: int) -> int:
#         global_position = sample_idx
#         seq_index = global_position // self.samples_per_num
#         cycle_index = seq_index % self.cycle_length
#         return self.min_components + cycle_index * self.components_step
#
#     def _get_rand_func(self, dist_type: str, range_min: float, range_max: float, decimal_places: int = 4,
#                        options: List[float] = None) -> callable:
#         """生成随机数函数（使用functools.partial替代lambda，确保可pickle）"""
#         if dist_type == "uniform":
#             # 用partial绑定参数，替代lambda
#             return functools.partial(uniform_rand, range_min, range_max, decimal_places)
#         elif dist_type == "normal":
#             return functools.partial(normal_rand, range_min, range_max, decimal_places)
#         elif dist_type == "truncated_normal":
#             return functools.partial(truncated_normal_rand, range_min, range_max, decimal_places)
#         elif dist_type == "discrete_uniform":
#             return functools.partial(discrete_uniform_rand, options)
#         else:
#             raise ValueError(f"不支持的分布类型：{dist_type}")
#
#     def _check_line_overlap(self, new_line: Dict, existing_lines: List[Dict]) -> bool:
#         if not existing_lines:
#             return False
#         new_geom = LineString(new_line["endpoints"])
#         for line in existing_lines:
#             existing_geom = LineString(line["endpoints"])
#             if new_geom.distance(existing_geom) < self.overlap_thresh:
#                 return True
#         return False
#
#     def _count_existing_samples(self) -> int:
#         if not os.path.exists(self.root_dir):
#             return 0
#         sample_pattern = re.compile(r"^sample_(\d{4})$")
#         existing_ids = []
#         for item in os.listdir(self.root_dir):
#             item_path = os.path.join(self.root_dir, item)
#             if os.path.isdir(item_path):
#                 match = sample_pattern.match(item)
#                 if match:
#                     try:
#                         existing_ids.append(int(match.group(1)))
#                     except ValueError:
#                         continue
#         return len(set(existing_ids))
#
#     def _convert_to_jsonable(self, data: Any) -> Any:
#         if isinstance(data, (np.float32, np.float64)):
#             return float(data)
#         elif isinstance(data, np.integer):
#             return int(data)
#         elif isinstance(data, np.ndarray):
#             return [self._convert_to_jsonable(v) for v in data.tolist()]
#         elif isinstance(data, dict):
#             return {k: self._convert_to_jsonable(v) for k, v in data.items()}
#         elif isinstance(data, (list, tuple)):
#             return type(data)(self._convert_to_jsonable(v) for v in data)
#         return data
#
#     # -------------------------- 样本生成与保存 --------------------------
#     def generate_source_matrix(
#             self,
#             components: List[Dict],
#             mesh_size: Tuple[int, int],
#             layout_domain: Tuple[float, float],
#             tolerance: float = 1e-8
#     ) -> np.ndarray:
#         tolerance = float(tolerance)
#         mesh_N, mesh_M = mesh_size
#         domain_width, domain_height = layout_domain
#         source_matrix = np.zeros((mesh_N, mesh_M), dtype=np.float64)
#
#         x_phys = np.linspace(0, domain_width, mesh_M)
#         y_phys = np.linspace(0, domain_height, mesh_N)
#         X_phys, Y_phys = np.meshgrid(x_phys, y_phys, indexing='xy')
#
#         for comp in components:
#             comp_id = comp["id"]
#             shape = comp["shape"]
#             cx = float(comp["center"][0])
#             cy = float(comp["center"][1])
#             power = float(comp["power"])
#
#             if shape == "rect":
#                 w = float(comp["width"])
#                 h = float(comp["height"])
#                 mask = (X_phys >= cx - w / 2 + tolerance) & (X_phys <= cx + w / 2 - tolerance) & \
#                        (Y_phys >= cy - h / 2 + tolerance) & (Y_phys <= cy + h / 2 - tolerance)
#             elif shape == "circle":
#                 r = float(comp["radius"])
#                 mask = (X_phys - cx) ** 2 + (Y_phys - cy) ** 2 <= r ** 2 + tolerance
#             elif shape == "capsule":
#                 length = float(comp["length"])
#                 width = float(comp["width"])
#                 rotation = int(comp.get("rotation", 0))
#                 radius = width / 2
#                 rect_len = length - width
#
#                 if rotation == 0:
#                     rect_mask = (X_phys >= cx - rect_len / 2 + tolerance) & (X_phys <= cx + rect_len / 2 - tolerance) & \
#                                 (Y_phys >= cy - radius + tolerance) & (Y_phys <= cy + radius - tolerance)
#                     left_circle_mask = (X_phys <= cx - rect_len / 2 + tolerance) & \
#                                        ((X_phys - (cx - rect_len / 2)) ** 2 + (Y_phys - cy) ** 2 <= radius ** 2 + tolerance)
#                     right_circle_mask = (X_phys >= cx + rect_len / 2 - tolerance) & \
#                                         ((X_phys - (cx + rect_len / 2)) ** 2 + (Y_phys - cy) ** 2 <= radius ** 2 + tolerance)
#                     mask = rect_mask | left_circle_mask | right_circle_mask
#                 elif rotation == 90:
#                     rect_mask = (X_phys >= cx - radius + tolerance) & (X_phys <= cx + radius - tolerance) & \
#                                 (Y_phys >= cy - rect_len / 2 + tolerance) & (Y_phys <= cy + rect_len / 2 - tolerance)
#                     bottom_circle_mask = (Y_phys <= cy - rect_len / 2 + tolerance) & \
#                                          ((X_phys - cx) ** 2 + (Y_phys - (cy - rect_len / 2)) ** 2 <= radius ** 2 + tolerance)
#                     top_circle_mask = (Y_phys >= cy + rect_len / 2 - tolerance) & \
#                                       ((X_phys - cx) ** 2 + (Y_phys - (cy + rect_len / 2)) ** 2 <= radius ** 2 + tolerance)
#                     mask = rect_mask | bottom_circle_mask | top_circle_mask
#                 else:
#                     raise ValueError(f"不支持的旋转角度：{rotation}°")
#             else:
#                 raise ValueError(f"不支持的形状：{shape}")
#
#             source_matrix[mask] = power
#         source_matrix[source_matrix < 0] = 0
#         return source_matrix
#
#     def _save_single_sample(self, sample_idx: int, data: Dict, layout_domain: Tuple[float, float],
#                             temp: float, kappa: float) -> None:
#         sample_num = sample_idx + 1
#         sample_dir = os.path.join(self.root_dir, f"sample_{sample_num:04d}")
#         os.makedirs(sample_dir, exist_ok=True)
#
#         integrated_info = {
#             "layout_domain": layout_domain,
#             "boundary_temperature": temp,
#             "material_kappa": kappa,
#             "component_count": len(data["components"]),
#             "components": data["components"],
#             "cooling_lines": data["cooling_lines"],
#             "units": {
#                 "length": "meter (m)",
#                 "temperature": "Kelvin (K)",
#                 "total_power": "Watt (W)",
#                 "heat_flux": "Watt per square meter (W/m²)",
#                 "thermal_conductivity": "Watt per meter Kelvin (W/(m·K))"
#             }
#         }
#         with open(os.path.join(sample_dir, "sample_info.json"), "w", encoding="utf-8") as f:
#             json.dump(integrated_info, f, indent=2, ensure_ascii=False)
#
#         np.save(os.path.join(sample_dir, "heat_source.npy"), data["heat_source"].astype(np.float32))
#         np.save(os.path.join(sample_dir, "temperature.npy"), data["temperature"].astype(np.float32))
#         np.save(os.path.join(sample_dir, "sdf.npy"), data["sdf"].astype(np.float32))
#         np.save(os.path.join(sample_dir, "cooling_sdf.npy"), data["cooling_sdf"].astype(np.float32))
#         plot_cooling_sdf(
#             sdf_matrix=data["cooling_sdf"],
#             x_range=data["x_range"],
#             y_range=data["y_range"],
#             save_path=os.path.join(sample_dir, "cooling_sdf.png")
#         )
#         plot_layout(
#             components=data["components"],
#             layout_domain=layout_domain,
#             mesh_size=self.mesh_size,
#             save_path=os.path.join(sample_dir, "layout.png")
#         )
#         plot_heat_source(
#             source_matrix=data["heat_source"],
#             layout_domain=layout_domain,
#             cooling_lines=data["cooling_lines"],
#             save_path=os.path.join(sample_dir, "heat_source.png")
#         )
#         plot_temperature_field(
#             temp_matrix=data["temperature"],
#             x_range=data["x_range"],
#             y_range=data["y_range"],
#             save_path=os.path.join(sample_dir, "temperature.png")
#         )
#         plot_sdf(
#             sdf_matrix=data["sdf"],
#             x_range=data["x_range"],
#             y_range=data["y_range"],
#             save_path=os.path.join(sample_dir, "sdf.png")
#         )
#
#     # -------------------------- 单个样本生成函数（供并行调用） --------------------------
#     def generate_single_sample(self, sample_idx: int) -> None:
#         """单个样本的生成逻辑，独立无依赖，适合并行"""
#         # 每个进程单独配置日志（避免多进程日志混乱）
#         logging.basicConfig(
#             level=logging.INFO,
#             format=f"%(asctime)s - %(processName)s - %(levelname)s - %(message)s"
#         )
#         sample_num = sample_idx + 1
#         try:
#             # 1. 生成基础参数
#             cooling_temp = self.cooling_temp_rand_func()
#             kappa = self.kappa if self.kappa_is_fixed else self.kappa_rand_func()
#             current_component_num = self._get_current_component_num(sample_idx)
#             logging.info(
#                 f"生成样本 {sample_num}/{self.num_samples}，"
#                 f"元件数量：{current_component_num}，"
#                 f"散热口温度：{cooling_temp}K，"
#                 f"导热系数：{kappa} W/(m·K)"
#             )
#
#             # 2. 生成元件与布局域
#             components = self._generate_components(current_component_num)
#             total_area = self._calculate_total_component_area(components)
#             logging.debug(f"生成{len(components)}个元件，总面积：{total_area:.4f}m²")
#             domain_side = self._get_matched_domain_size(total_area)
#             layout_domain = (domain_side, domain_side)
#             logging.info(f"匹配布局域：{layout_domain}（元件占比{total_area / (domain_side**2):.2%}）")
#
#             # 3. 元件布局
#             seq_ls = SeqLS(layout_domain, self.mesh_size)
#             placed_components = seq_ls.layout_sampling(
#                 components=components,
#                 max_sampling_attempts=self.layout_attempts
#             )
#             if len(placed_components) != current_component_num:
#                 logging.warning(f"样本 {sample_num} 布局不完整，跳过")
#                 return
#
#             # 4. 处理元件坐标精度
#             coord_precision = self.decimal_precision["coordinates"]
#             for comp in placed_components:
#                 if isinstance(comp["center"], np.ndarray):
#                     comp["center"] = tuple(round(float(c), coord_precision) for c in comp["center"].tolist())
#                 else:
#                     comp["center"] = tuple(round(float(c), coord_precision) for c in comp["center"])
#                 if comp["shape"] == "rect":
#                     comp["width"] = float(comp["width"])
#                     comp["height"] = float(comp["height"])
#                 elif comp["shape"] == "circle":
#                     comp["radius"] = float(comp["radius"])
#                 elif comp["shape"] == "capsule":
#                     comp["length"] = float(comp["length"])
#                     comp["width"] = float(comp["width"])
#                     comp["rotation"] = int(comp["rotation"])
#                 comp["total_power"] = float(comp["total_power"])
#                 comp["power"] = float(comp["power"])
#
#             # 5. 生成散热线与温度场
#             cooling_lines = self._generate_cooling_lines(layout_domain)
#             temp_solver = TemperatureFieldSolver(
#                 layout_domain=layout_domain,
#                 mesh_size=self.mesh_size,
#                 u0=cooling_temp,
#                 tolerance=float(self.numerical_tolerance),
#                 kappa=kappa
#             )
#             bcs = [line["endpoints"] for line in cooling_lines]
#             temp_solver.set_boundary_conditions(bcs)
#
#             # 6. 生成热源矩阵与温度求解
#             heat_sources = []
#             for comp in placed_components:
#                 src = {
#                     "shape": comp["shape"],
#                     "center": comp["center"],
#                     "power": comp["power"],
#                     "total_power": comp["total_power"]
#                 }
#                 if comp["shape"] == "rect":
#                     src["width"], src["height"] = comp["width"], comp["height"]
#                 elif comp["shape"] == "circle":
#                     src["radius"] = comp["radius"]
#                 elif comp["shape"] == "capsule":
#                     src["length"], src["width"] = comp["length"], comp["width"]
#                     src["rotation"] = comp["rotation"]
#                 heat_sources.append(src)
#
#             _ = temp_solver.generate_source_matrix(heat_sources)
#             u_sol, V = temp_solver.solve()
#             dof_coords = V.tabulate_dof_coordinates()
#             x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
#             solution_values = u_sol.x.array
#
#             # 7. 温度场插值与SDF计算
#             x_range = (np.min(x_dof), np.max(x_dof))
#             y_range = (np.min(y_dof), np.max(y_dof))
#             x_step, y_step = layout_domain[0] / self.mesh_M, layout_domain[1] / self.mesh_N
#             x_grid = np.linspace(x_step / 2, layout_domain[0] - x_step / 2, self.mesh_M)
#             y_grid = np.linspace(y_step / 2, layout_domain[1] - y_step / 2, self.mesh_N)
#             X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')
#
#             temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
#             temp_grid[np.isnan(temp_grid)] = cooling_temp
#             F_grid = self.generate_source_matrix(
#                 components=placed_components,
#                 mesh_size=self.mesh_size,
#                 layout_domain=layout_domain,
#                 tolerance=self.numerical_tolerance
#             )
#             sdf = compute_sdf(placed_components, X_grid, Y_grid)
#             cooling_sdf = compute_cooling_sdf(cooling_lines, X_grid, Y_grid)
#
#             # 8. 保存样本
#             sample_data = {
#                 "components": self._convert_to_jsonable(placed_components),
#                 "cooling_lines": self._convert_to_jsonable(cooling_lines),
#                 "heat_source": F_grid,
#                 "temperature": temp_grid,
#                 "sdf": sdf,
#                 "cooling_sdf": cooling_sdf,
#                 "x_range": x_range,
#                 "y_range": y_range
#             }
#             self._save_single_sample(
#                 sample_idx, sample_data, layout_domain,
#                 cooling_temp, kappa
#             )
#             logging.info(f"样本 {sample_num} 生成完成")
#
#         except Exception as e:
#             logging.error(f"样本 {sample_num} 生成失败: {str(e)}", exc_info=True)
#
#
# # -------------------------- 并行执行入口 --------------------------
# def main():
#     # 1. 主进程初始化配置（使用你的配置文件路径 con_0918.yaml）
#     config_path = "config.yaml"
#     generator = DataGenerator(config_path=config_path)
#     # 需要处理的样本索引：从已生成数量到总样本数-1
#     need_process_indices = list(range(generator.count, generator.num_samples))
#     if not need_process_indices:
#         logging.info("无需要生成的样本，程序退出")
#         return
#
#     # 2. 配置并行进程数（适配你的服务器：64物理核心，设为32个进程，平衡效率与资源）
#     # process_num = min(32, multiprocessing.cpu_count() // 2)
#     process_num = multiprocessing.cpu_count() // 3
#     logging.info(f"启动 {process_num} 个进程并行生成样本（服务器物理核心数：{multiprocessing.cpu_count()//2}）")
#
#     # 3. 创建进程池，执行并行任务
#     with multiprocessing.Pool(processes=process_num) as pool:
#         pool.map(generator.generate_single_sample, need_process_indices)
#
#     logging.info(f"所有样本生成完成！\n单个样本路径: {generator.root_dir}/sample_XXXX\n")
#
#
# if __name__ == "__main__":
#     # 解决多进程中numpy随机种子重复问题（确保每个进程随机数独立）
#     np.random.seed(None)
#     random.seed(None)
#     main()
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
import time
from typing import List, Dict, Tuple, Any
from scipy.interpolate import griddata
from shapely.geometry import LineString
from scipy.stats import truncnorm
import multiprocessing
from multiprocessing import Pool
from logging.handlers import RotatingFileHandler
import fcntl  # 日志文件锁，解决多进程写入冲突


# -------------------------- 信号处理：优雅释放资源 --------------------------
def handle_sigterm(signum, frame):
    logging.error(f"捕获到信号 {signum}，程序将优雅退出")
    try:
        from mpi4py import MPI
        if MPI and MPI.Is_initialized() and not MPI.Is_finalized():
            MPI.Finalize()
    except ImportError:
        pass
    sys.exit(1)


signal.signal(signal.SIGTERM, handle_sigterm)


# -------------------------- 全局随机函数 --------------------------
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


# -------------------------- 导入外部依赖 --------------------------
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)

from SeqLS import SeqLS
from test_fenicsx_solver_new import TemperatureFieldSolver
from utils import plot_sdf, plot_temperature_field, plot_layout, compute_sdf, plot_heat_source, \
    compute_cooling_mask, compute_cooling_sdf, plot_cooling_sdf


# -------------------------- 带文件锁的日志处理器 --------------------------
class LockedRotatingFileHandler(RotatingFileHandler):
    """解决多进程日志写入冲突"""

    def emit(self, record):
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)  # 加锁
            super().emit(record)
        finally:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)  # 释放锁


# -------------------------- 核心类：DataGenerator --------------------------
class DataGenerator:
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)

        # 小数精度配置
        self.decimal_precision = self.config.get("decimal_precision", {})
        self._init_default_precisions()

        # 元件数量配置
        self.component_num_cfg = self.config["component"]["num_components_range"]
        self.min_components = self.component_num_cfg["min"]
        self.max_components = self.component_num_cfg["max"]
        self.components_step = self.component_num_cfg["step"]
        self.samples_per_num = self.component_num_cfg["samples_per_num"]

        self.cycle_length = (self.max_components - self.min_components) // self.components_step + 1
        self.samples_per_cycle = self.cycle_length * self.samples_per_num
        self._validate_component_num_config()

        # 功率区间配置
        self.power_ranges = self.config["component"]["power_ranges"]
        self._validate_power_ranges()
        self.power_range_funcs = self._init_power_range_funcs()
        self.force_power_proportion = self.config["component"].get("force_power_proportion", False)
        self.high_power_range_idx = self._get_high_power_range_idx()
        self.low_power_range_indices = self._get_low_power_range_indices()

        # 其他元件参数
        self.layout_attempts = self.config["component"]["max_sampling_attempts"]
        self.component_distribution = self.config["component"]["distribution"]
        self.shapes = self.config["component"]["shapes"]
        self.shape_probs = self.config["component"]["shape_probs"]
        self.area_ratio_range = self.config["component"]["area_ratio_range"]
        self.area_ratio_step = self.config["component"]["area_ratio_step"]
        self.area_ratio_options = self._generate_area_ratio_options()

        # 散热线段参数
        self.min_lines = self.config["cooling_lines"]["min_num"]
        self.max_lines = self.config["cooling_lines"]["max_num"]
        self.cooling_max_attempts = self.config["cooling_lines"]["max_attempts"]
        self.cooling_edges = self.config["cooling_lines"]["edges"]
        self.overlap_thresh = self.config["cooling_lines"]["overlap_threshold"]
        self.cooling_line_len_range = self.config["cooling_lines"]["length_range"]
        self.cooling_line_distribution = self.config["cooling_lines"].get("distribution", "uniform")

        # 散热口温度参数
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

        # 导热系数配置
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

        # 布局域与网格参数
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

        # 存储与随机函数
        self.root_dir = self.config["save_root"]
        os.makedirs(self.root_dir, exist_ok=True)
        self.cooling_line_rand_func = self._get_rand_func(
            dist_type=self.cooling_line_distribution,
            range_min=self.cooling_line_len_range[0],
            range_max=self.cooling_line_len_range[1],
            decimal_places=self.decimal_precision["cooling_line_length"]
        )

        # 断点续跑
        self.count = self._count_existing_samples()
        self.mpi_initialized = False  # MPI初始化标记

        if multiprocessing.current_process().name == "MainProcess":
            logging.info(f"检测到已生成 {self.count} 个样本，将从 {self.count + 1} 开始")
            logging.info(
                f"元件数量周期：{self.min_components}→...→{self.max_components}（共{self.cycle_length}个数量），"
                f"每个数量生成{self.samples_per_num}个样本，每个周期共{self.samples_per_cycle}个样本"
            )

    # -------------------------- 配置加载与验证 --------------------------
    def _load_config(self, config_path: str = None) -> dict:
        if not config_path:
            raise ValueError("配置文件路径不能为空！")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在：{config_path}")
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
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

    def _validate_component_num_config(self) -> None:
        if self.min_components > self.max_components:
            raise ValueError(f"min_components > max_components")
        if self.components_step <= 0:
            raise ValueError(f"步长必须为正数")
        if self.samples_per_num <= 0:
            raise ValueError(f"每个数量的样本数必须为正数")

    def _validate_power_ranges(self) -> None:
        if not isinstance(self.power_ranges, list) or len(self.power_ranges) == 0:
            raise ValueError("power_ranges必须是至少一个区间的列表")
        high_power_count = 0
        for r in self.power_ranges:
            required = ["min", "max", "step", "distribution", "weight"]
            for key in required:
                if key not in r:
                    raise KeyError(f"功率区间缺少参数：{key}")
            if r.get("is_high_power", False):
                high_power_count += 1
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
            func = self._get_rand_func(
                dist_type=dist_type,
                range_min=min_val,
                range_max=max_val,
                decimal_places=self.decimal_precision["power_values"],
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
        raise RuntimeError("未找到高功率区间")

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
        return [max(0, c) for c in counts]

    # -------------------------- 元件生成 --------------------------
    def _generate_components(self, num_components: int) -> list:
        components = []
        if self.force_power_proportion:
            high_power_weight = self.power_ranges[self.high_power_range_idx]["weight"]
            num_high = int(round(num_components * high_power_weight))
            num_high = max(0, min(num_high, num_components))
            num_low = num_components - num_high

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

        if force_range_idx is not None:
            chosen_range = self.power_range_funcs[force_range_idx]
        else:
            all_weights = [rf["weight"] for rf in self.power_range_funcs]
            chosen_range = random.choices(self.power_range_funcs, weights=all_weights, k=1)[0]

        params["total_power"] = chosen_range["func"]()
        params["area"] = self._calculate_component_area(params)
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
        return [float(x) for x in candidates.tolist()]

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
                raise RuntimeError(f"元件总面积过大，无法匹配布局域")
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
            if os.path.isdir(item_path) and sample_pattern.match(item):
                try:
                    existing_ids.append(int(sample_pattern.match(item).group(1)))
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

    # -------------------------- 单个样本生成函数 --------------------------
    def generate_single_sample(self, sample_idx: int) -> None:
        logger = logging.getLogger()
        sample_num = sample_idx + 1
        temp_solver = None
        try:
            # MPI初始化（若需要）
            mpi_initialized = False
            try:
                from mpi4py import MPI
                if not MPI.Is_initialized():
                    MPI.Init()
                    mpi_initialized = True
            except ImportError:
                MPI = None

            # 生成基础参数
            cooling_temp = self.cooling_temp_rand_func()
            kappa = self.kappa if self.kappa_is_fixed else self.kappa_rand_func()
            current_component_num = self._get_current_component_num(sample_idx)
            logger.info(
                f"生成样本 {sample_num}/{self.num_samples}，"
                f"元件数量：{current_component_num}，"
                f"散热口温度：{cooling_temp}K，"
                f"导热系数：{kappa} W/(m·K)"
            )

            # 生成元件与布局域
            components = self._generate_components(current_component_num)
            total_area = self._calculate_total_component_area(components)
            domain_side = self._get_matched_domain_size(total_area)
            layout_domain = (domain_side, domain_side)
            logger.info(f"匹配布局域：{layout_domain}（元件占比{total_area / (domain_side ** 2):.2%}）")

            # 元件布局
            seq_ls = SeqLS(layout_domain, self.mesh_size)
            placed_components = seq_ls.layout_sampling(
                components=components,
                max_sampling_attempts=self.layout_attempts
            )
            if len(placed_components) != current_component_num:
                logger.warning(f"样本 {sample_num} 布局不完整，跳过")
                return

            # 处理元件坐标精度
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

            # 生成散热线与温度场
            cooling_lines = self._generate_cooling_lines(layout_domain)
            temp_solver = TemperatureFieldSolver(
                layout_domain=layout_domain,
                mesh_size=self.mesh_size,
                u0=cooling_temp,
                tolerance=float(self.numerical_tolerance),
                kappa=kappa
            )
            bcs = [line["endpoints"] for line in cooling_lines]
            temp_solver.set_boundary_conditions(bcs)

            # 生成热源矩阵与温度求解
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

            # 温度场插值
            x_range = (np.min(x_dof), np.max(x_dof))
            y_range = (np.min(y_dof), np.max(y_dof))
            x_step, y_step = layout_domain[0] / self.mesh_M, layout_domain[1] / self.mesh_N
            x_grid = np.linspace(x_step / 2, layout_domain[0] - x_step / 2, self.mesh_M)
            y_grid = np.linspace(y_step / 2, layout_domain[1] - y_step / 2, self.mesh_N)
            X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')

            temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
            temp_grid[np.isnan(temp_grid)] = cooling_temp

            # 生成SDF与热源矩阵
            F_grid = self.generate_source_matrix(
                components=placed_components,
                mesh_size=self.mesh_size,
                layout_domain=layout_domain,
                tolerance=self.numerical_tolerance
            )
            sdf = compute_sdf(placed_components, X_grid, Y_grid)
            cooling_sdf = compute_cooling_sdf(cooling_lines, X_grid, Y_grid)

            # 保存样本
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

        except Exception as e:
            logger.error(f"样本 {sample_num} 生成失败: {str(e)}", exc_info=True)
        finally:
            # 释放资源
            if temp_solver is not None:
                del temp_solver
            # 释放MPI资源
            try:
                from mpi4py import MPI
                if MPI and mpi_initialized and MPI.Is_initialized() and not MPI.Is_finalized():
                    MPI.Finalize()
            except ImportError:
                pass


# -------------------------- 主函数（日志配置核心修复） --------------------------
def main():
    # 1. 日志配置：同时输出到控制台和文件（带锁确保多进程写入）
    log_file = "data_generator.log"
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)  # 确保INFO及以上级别日志被捕获

    # 移除默认处理器，避免重复输出
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # 格式统一：时间-进程名-级别-消息
    formatter = logging.Formatter("%(asctime)s - %(processName)s - %(levelname)s - %(message)s")

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出（带锁+滚动）
    file_handler = LockedRotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 修复：使用行缓冲模式（1）替代无缓冲模式（0）
    # 文本模式下不支持无缓冲，行缓冲会在换行时自动刷新
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', 1)
    sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', 1)

    # 2. 加载配置
    config_path = "config.yaml"
    try:
        generator = DataGenerator(config_path=config_path)
    except Exception as e:
        logger.error(f"初始化失败：{str(e)}", exc_info=True)
        sys.exit(1)

    # 3. 确定待生成样本
    need_process_indices = list(range(generator.count, generator.num_samples))
    if not need_process_indices:
        logger.info("无需要生成的样本，程序退出")
        sys.exit(0)

    # 4. 启动进程池
    process_num = min(multiprocessing.cpu_count() // 3, 32)
    logger.info(f"启动 {process_num} 个进程并行生成样本（CPU核心数：{multiprocessing.cpu_count()}）")

    try:
        with Pool(processes=process_num) as pool:
            for _ in pool.imap_unordered(generator.generate_single_sample, need_process_indices):
                pass

        logger.info(f"所有样本生成完成！样本路径: {generator.root_dir}/sample_XXXX")
    except KeyboardInterrupt:
        logger.error("捕获到键盘中断，程序退出")
    finally:
        # 释放主进程MPI资源
        try:
            from mpi4py import MPI
            if MPI and MPI.Is_initialized() and not MPI.Is_finalized():
                MPI.Finalize()
        except ImportError:
            pass
        sys.exit(0)


if __name__ == "__main__":
    np.random.seed(None)
    random.seed(None)
    main()
