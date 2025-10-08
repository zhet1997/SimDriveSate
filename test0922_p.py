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
import fcntl  # 日志文件锁，避免多进程冲突
from mpi4py import MPI  # 提前导入MPI，确保隔离逻辑生效


# -------------------------- 1. 全局信号处理：优雅退出+MPI资源释放 --------------------------
def handle_sigterm(signum, frame):
    """捕获SIGTERM/CTRL+C，释放MPI资源后退出"""
    logger = logging.getLogger()
    logger.error(f"捕获到终止信号 {signum}，正在释放资源...")
    # 强制释放MPI资源
    if MPI.Is_initialized() and not MPI.Is_finalized():
        MPI.Finalize()
    sys.exit(1)


# 注册信号处理（覆盖常见终止场景）
signal.signal(signal.SIGTERM, handle_sigterm)
signal.signal(signal.SIGINT, handle_sigterm)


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
        raise ValueError("离散均匀分布需要非空options")
    return random.choice(options)


# -------------------------- 3. 导入外部依赖（元件布局+温度求解） --------------------------
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)

from SeqLS import SeqLS  # 元件布局算法
from test_fenicsx_solver_new import TemperatureFieldSolver  # 温度场求解器
from utils import (
    plot_sdf, plot_temperature_field, plot_layout, compute_sdf,
    plot_heat_source, compute_cooling_sdf, plot_cooling_sdf
)  # 可视化与辅助函数


# -------------------------- 4. 带锁日志处理器（多进程日志不混乱） --------------------------
class LockedRotatingFileHandler(RotatingFileHandler):
    """多进程安全的日志处理器：写入前加锁，写完释放"""

    def emit(self, record):
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)  # 排他锁
            super().emit(record)
        finally:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)  # 释放锁


# -------------------------- 5. 核心类：整合“元件调整+并行生成” --------------------------
class PartialAdjustDataGenerator:
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)
        self._init_basic_config()  # 基础参数初始化
        self._init_adjust_config()  # 元件调整相关配置
        self._init_temperature_config()  # 温度控制配置
        self._init_parallel_config()  # 并行相关配置

        # 关键：获取源数据集所有样本信息（按编号排序）
        self.src_info_list, self.src_sample_nums = self._get_source_sample_info()
        self.total_src_samples = len(self.src_info_list)

        # 断点续跑：统计已生成样本数（仅主进程执行）
        self.existing_count = self._count_existing_samples()
        self.to_generate_count = self.total_src_samples - self.existing_count

        if multiprocessing.current_process().name == "MainProcess":
            logging.info(
                f"初始化完成：\n"
                f"  源数据集：{self.source_dataset}（共{self.total_src_samples}个样本）\n"
                f"  目标数据集：{self.target_dataset}\n"
                f"  已生成样本：{self.existing_count}个，待生成：{self.to_generate_count}个\n"
                f"  元件调整比例：{self.adjust_ratio}，布局最大尝试次数：{self.max_layout_attempts}"
            )

        # MPI状态标记（子进程独立管理）
        self.mpi_initialized = False

    # -------------------------- 配置初始化（分模块清晰） --------------------------
    def _load_config(self, config_path: str) -> dict:
        """加载YAML配置，校验核心字段（移除num_samples依赖）"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在：{config_path}")
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            # 校验核心配置字段（删除num_samples）
            required = ["source_dataset", "target_dataset", "adjust_ratio",
                        "max_layout_attempts", "max_temp_threshold"]
            for key in required:
                if key not in config:
                    raise KeyError(f"配置缺少核心字段：{key}")
            return config
        except yaml.YAMLError as e:
            raise ValueError(f"YAML格式错误：{str(e)}")

    def _init_basic_config(self):
        """基础路径、小数精度配置（移除num_samples）"""
        self.source_dataset = self.config["source_dataset"]
        self.target_dataset = self.config["target_dataset"]
        os.makedirs(self.target_dataset, exist_ok=True)

        # 小数精度（默认值+配置覆盖）
        self.decimal_precision = {
            "coordinates": 3,
            "component_dimensions": 3,
            "power": 2,
            "temperature": 2
        }
        if "decimal_precision" in self.config:
            self.decimal_precision.update(self.config["decimal_precision"])

    def _init_adjust_config(self):
        """元件调整、布局相关配置"""
        self.adjust_ratio = self.config["adjust_ratio"]  # 调整元件比例
        self.max_layout_attempts = self.config["max_layout_attempts"]  # 基础布局尝试次数
        self.layout_retry_count = self.config.get("layout_retry_count", 3)  # 布局重试次数
        self.overlap_threshold = self.config.get("overlap_threshold", 0.004)  # 重叠检测阈值

        # 大元件保护：面积超过阈值的元件尽量不调整
        self.large_comp_threshold = self.config.get("large_comp_threshold", 0.04)  # 0.04㎡
        self.mesh_size = self.config.get("mesh_size", (256, 256))  # 布局网格尺寸

    def _init_temperature_config(self):
        """温度控制、功率调整配置"""
        self.max_temp_threshold = self.config["max_temp_threshold"]  # 最高温阈值（默认400K）
        self.temp_adjust_retry = self.config.get("temp_adjust_retry", 3)  # 温度调整重试次数
        self.power_step = self.config.get("power_step", 0.05)  # 功率调整步长

        # 功率范围（从配置或默认值）
        self.power_ranges = self.config.get("power_ranges", {
            "low": {"min": 5.0, "max": 20.0},
            "high": {"min": 30.0, "max": 50.0}
        })

    def _init_parallel_config(self):
        """并行进程配置"""
        self.max_processes = self.config.get("max_processes", min(multiprocessing.cpu_count() // 3, 32))  # 进程数限制
        self.log_dir = self.config.get("log_dir", "./parallel_logs")  # 日志目录
        os.makedirs(self.log_dir, exist_ok=True)

    # -------------------------- 辅助工具方法（核心：源样本信息获取） --------------------------
    def _count_existing_samples(self) -> int:
        """统计目标目录中已生成的样本数（按sample_XXXX格式）"""
        if not os.path.exists(self.target_dataset):
            return 0
        sample_pattern = re.compile(r"^sample_(\d{4})$")
        existing = []
        for item in os.listdir(self.target_dataset):
            if os.path.isdir(os.path.join(self.target_dataset, item)):
                match = sample_pattern.match(item)
                if match:
                    existing.append(int(match.group(1)))
        return len(set(existing)) if existing else 0

    def _get_source_sample_info(self) -> Tuple[List[str], List[int]]:
        """
        获取源数据集中所有样本的info路径+编号（按编号排序）
        返回：(info路径列表, 样本编号列表)
        """
        sample_info = []  # 存储 (样本编号, info路径)
        sample_pattern = re.compile(r"^sample_(\d{4})$")  # 匹配sample_0001格式目录

        # 遍历源数据集，收集所有样本
        for root, dirs, files in os.walk(self.source_dataset):
            # 检查当前目录是否是样本目录（如sample_0005）
            current_dir = os.path.basename(root)
            match = sample_pattern.match(current_dir)
            if match and "sample_info.json" in files:
                sample_num = int(match.group(1))
                info_path = os.path.join(root, "sample_info.json")
                sample_info.append((sample_num, info_path))

        # 按样本编号排序（确保顺序和源数据集一致）
        sample_info.sort(key=lambda x: x[0])
        # 拆分路径和编号
        sample_nums = [item[0] for item in sample_info]
        info_paths = [item[1] for item in sample_info]

        if len(sample_info) == 0:
            raise RuntimeError(f"源数据集{self.source_dataset}中未找到任何sample_XXXX目录")

        logging.info(f"从源数据集找到{len(sample_info)}个样本，按编号排序完成")
        return info_paths, sample_nums

    def _calculate_comp_area(self, comp: Dict) -> float:
        """计算元件面积（区分形状）"""
        shape = comp["shape"]
        if shape == "rect":
            return comp["width"] * comp["height"]
        elif shape == "circle":
            return np.pi * (comp["radius"]) ** 2
        elif shape == "capsule":
            length, width = comp["length"], comp["width"]
            return length * width + np.pi * (width / 2) ** 2
        else:
            raise ValueError(f"不支持的元件形状：{shape}")

    def _classify_comp_power(self, comp: Dict) -> str:
        """分类元件功率类型（低/高）"""
        power = comp["total_power"]
        if self.power_ranges["low"]["min"] <= power <= self.power_ranges["low"]["max"]:
            return "low"
        elif self.power_ranges["high"]["min"] <= power <= self.power_ranges["high"]["max"]:
            return "high"
        else:
            raise ValueError(f"元件ID{comp['id']}功率{power}W超出范围！")

    # -------------------------- 核心：元件布局调整（带重试+大元件保护） --------------------------
    def _adjust_component_positions(self, components: List[Dict], layout_domain: Tuple[float, float]) -> List[Dict]:
        """
        调整部分元件位置：
        1. 优先调整小元件，大元件尽量固定
        2. 多次重试布局，动态增加尝试次数
        """
        num_total = len(components)
        num_adjust = max(1, int(num_total * self.adjust_ratio))  # 需调整的元件数

        # 1. 区分大/小元件（大元件尽量不调整）
        large_comp_ids = [
            comp["id"] for comp in components
            if self._calculate_comp_area(comp) > self.large_comp_threshold
        ]
        small_comp_indices = [
            i for i, comp in enumerate(components)
            if comp["id"] not in large_comp_ids
        ]
        large_comp_indices = [
            i for i, comp in enumerate(components)
            if comp["id"] in large_comp_ids
        ]

        # 2. 选择待调整的元件（优先小元件）
        if len(small_comp_indices) >= num_adjust:
            adjust_indices = random.sample(small_comp_indices, num_adjust)
        else:
            # 小元件不足时，补充大元件（尽量少）
            need_more = num_adjust - len(small_comp_indices)
            adjust_indices = small_comp_indices + random.sample(large_comp_indices, need_more)

        # 3. 多次重试布局（每次增加尝试次数）
        for retry in range(self.layout_retry_count):
            # 构造布局输入：待调整元件删除center，固定元件保留
            comps_for_layout = []
            for i, comp in enumerate(components):
                comp_copy = comp.copy()
                if i in adjust_indices:
                    comp_copy.pop("center", None)  # 安全删除，避免KeyError
                comps_for_layout.append(comp_copy)

            # 调用SeqLS布局（动态增加尝试次数）
            seq_ls = SeqLS(layout_domain, self.mesh_size)
            attempts = self.max_layout_attempts + retry * 50  # 每次重试+50次
            placed_comps = seq_ls.layout_sampling(comps_for_layout, max_sampling_attempts=attempts)

            # 布局成功：返回结果
            if len(placed_comps) == num_total:
                logging.debug(
                    f"布局重试{retry + 1}次成功：调整{len(adjust_indices)}个元件，"
                    f"大元件{len(large_comp_ids)}个，小元件{len(small_comp_indices)}个"
                )
                return placed_comps

        # 多次重试失败：抛出异常
        raise RuntimeError(
            f"经{self.layout_retry_count}次布局重试失败："
            f"目标{num_total}个元件，最后一次仅布局{len(placed_comps)}个"
        )

    # -------------------------- 核心：温度超限时调整功率 --------------------------
    def _adjust_comp_power(self, components: List[Dict], temp_excess: float) -> List[Dict]:
        """
        温度超标时调整功率：
        1. 优先降低高功率元件
        2. 确保功率在配置范围内，且符合步长/小数精度
        """
        adjusted_comps = [comp.copy() for comp in components]
        # 分类高/低功率元件索引
        high_comp_indices = [
            i for i, comp in enumerate(adjusted_comps)
            if self._classify_comp_power(comp) == "high"
        ]
        low_comp_indices = [
            i for i, comp in enumerate(adjusted_comps)
            if self._classify_comp_power(comp) == "low"
        ]
        target_indices = high_comp_indices if high_comp_indices else low_comp_indices

        # 计算功率调整幅度（温度超得越多，调得越多）
        adjust_amount = min(
            self.power_step * 2,  # 单次最大调2个步长
            self.power_step * (1 + int(temp_excess / 20))  # 每超20K多调1步
        )
        adjust_amount = round(adjust_amount, self.decimal_precision["power"])

        # 调整目标元件功率
        for i in target_indices[:3]:  # 每次最多调3个，避免功率过低
            comp = adjusted_comps[i]
            current_p = comp["total_power"]
            new_p = current_p - adjust_amount

            # 确保功率在对应范围
            p_type = self._classify_comp_power(comp)
            new_p = max(self.power_ranges[p_type]["min"], new_p)  # 不低于最小值
            # 按步长对齐+固定小数精度
            new_p = round(new_p / self.power_step) * self.power_step
            new_p = round(new_p, self.decimal_precision["power"])

            # 更新功率相关字段
            comp["total_power"] = new_p
            comp["power"] = new_p / self._calculate_comp_area(comp)
            logging.debug(
                f"调整元件ID{comp['id']}功率：{current_p}W → {new_p}W（类型：{p_type}）"
            )

        return adjusted_comps

    # -------------------------- 核心：求解温度场（MPI隔离） --------------------------
    def _solve_temperature(self, components: List[Dict], layout_domain: Tuple[float, float],
                           cooling_lines: List[Dict], cooling_temp: float, kappa: float) -> Tuple[np.ndarray, ...]:
        """求解温度场，返回网格矩阵+坐标（确保MPI独立）"""
        # 初始化温度求解器（移除不支持的comm参数）
        solver = TemperatureFieldSolver(
            layout_domain=layout_domain,
            mesh_size=self.mesh_size,
            u0=cooling_temp,
            tolerance=1e-8,
            kappa=kappa
        )
        solver.set_boundary_conditions([line["endpoints"] for line in cooling_lines])

        # 构造热源输入
        heat_sources = []
        for comp in components:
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
        solver.generate_source_matrix(heat_sources)

        # 求解温度场
        u_sol, func_space = solver.solve()
        dof_coords = func_space.tabulate_dof_coordinates()
        x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
        sol_values = u_sol.x.array

        # 插值为网格矩阵
        x_step = layout_domain[0] / self.mesh_size[1]
        y_step = layout_domain[1] / self.mesh_size[0]
        x_grid = np.linspace(x_step / 2, layout_domain[0] - x_step / 2, self.mesh_size[1])
        y_grid = np.linspace(y_step / 2, layout_domain[1] - y_step / 2, self.mesh_size[0])
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')

        # 插值+填充NaN（边界用冷却温度）
        temp_grid = griddata((x_dof, y_dof), sol_values, (X_grid, Y_grid), method='cubic')
        temp_grid[np.isnan(temp_grid)] = cooling_temp

        # 生成热源矩阵（用于保存）
        F_grid = self._generate_heat_source_matrix(components, layout_domain)
        return temp_grid, F_grid, X_grid, Y_grid, x_grid, y_grid

    def _generate_heat_source_matrix(self, components: List[Dict], layout_domain: Tuple[float, float]) -> np.ndarray:
        """生成热源矩阵（与原数据格式一致）"""
        mesh_N, mesh_M = self.mesh_size
        domain_w, domain_h = layout_domain
        F_grid = np.zeros((mesh_N, mesh_M), dtype=np.float32)

        # 生成物理坐标网格
        x_phys = np.linspace(0, domain_w, mesh_M)
        y_phys = np.linspace(0, domain_h, mesh_N)
        X_phys, Y_phys = np.meshgrid(x_phys, y_phys, indexing='xy')

        # 填充每个元件的热源
        for comp in components:
            shape = comp["shape"]
            cx, cy = comp["center"]
            power = comp["power"]
            tol = 1e-8  # 数值容忍度

            if shape == "rect":
                w, h = comp["width"], comp["height"]
                mask = (X_phys >= cx - w / 2 + tol) & (X_phys <= cx + w / 2 - tol) & \
                       (Y_phys >= cy - h / 2 + tol) & (Y_phys <= cy + h / 2 - tol)
            elif shape == "circle":
                r = comp["radius"]
                mask = (X_phys - cx) ** 2 + (Y_phys - cy) ** 2 <= r ** 2 + tol
            elif shape == "capsule":
                length, width = comp["length"], comp["width"]
                rotation = comp["rotation"]
                r = width / 2
                rect_len = length - width

                if rotation == 0:
                    rect_mask = (X_phys >= cx - rect_len / 2 + tol) & (X_phys <= cx + rect_len / 2 - tol) & \
                                (Y_phys >= cy - r + tol) & (Y_phys <= cy + r - tol)
                    left_circle = (X_phys <= cx - rect_len / 2 + tol) & \
                                  ((X_phys - (cx - rect_len / 2)) ** 2 + (Y_phys - cy) ** 2 <= r ** 2 + tol)
                    right_circle = (X_phys >= cx + rect_len / 2 - tol) & \
                                   ((X_phys - (cx + rect_len / 2)) ** 2 + (Y_phys - cy) ** 2 <= r ** 2 + tol)
                    mask = rect_mask | left_circle | right_circle
                else:
                    rect_mask = (X_phys >= cx - r + tol) & (X_phys <= cx + r - tol) & \
                                (Y_phys >= cy - rect_len / 2 + tol) & (Y_phys <= cy + rect_len / 2 - tol)
                    bottom_circle = (Y_phys <= cy - rect_len / 2 + tol) & \
                                    ((X_phys - cx) ** 2 + (Y_phys - (cy - rect_len / 2)) ** 2 <= r ** 2 + tol)
                    top_circle = (Y_phys >= cy + rect_len / 2 - tol) & \
                                 ((X_phys - cx) ** 2 + (Y_phys - (cy + rect_len / 2)) ** 2 <= r ** 2 + tol)
                    mask = rect_mask | bottom_circle | top_circle
            else:
                continue  # 未知形状跳过

            F_grid[mask] = power
        F_grid[F_grid < 0] = 0  # 确保非负
        return F_grid

    # -------------------------- 核心：单个样本生成（按源样本编号） --------------------------
    def _generate_single_sample(self, task: Tuple[int, str]) -> bool:
        """
        单个样本生成逻辑（子进程调用）：
        task格式：(源样本编号, sample_info.json路径)
        返回：成功True/失败False
        """
        sample_num, info_path = task  # 用源样本编号，确保和源样本对应
        sample_dir = os.path.join(self.target_dataset, f"sample_{sample_num:04d}")

        # 初始化子进程日志（独立文件）
        logger = logging.getLogger(f"Process-{os.getpid()}")
        logger.setLevel(logging.INFO)
        log_file = os.path.join(self.log_dir, f"sample_{sample_num:04d}.log")
        handler = LockedRotatingFileHandler(log_file, maxBytes=1024 * 1024, backupCount=1)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)

        try:
            # 1. 初始化MPI（子进程独立）
            if not MPI.Is_initialized():
                MPI.Init()
                self.mpi_initialized = True
            logger.info(f"开始处理样本 {sample_num:04d}：{info_path}")

            # 2. 读取源样本信息
            with open(info_path, "r", encoding="utf-8") as f:
                src_info = json.load(f)
            layout_domain = src_info["layout_domain"]
            components = src_info["components"]
            cooling_lines = src_info["cooling_lines"]
            cooling_temp = src_info["boundary_temperature"]
            kappa = src_info["material_kappa"]

            # 3. 调整元件位置（带重试）
            try:
                adjusted_comps = self._adjust_component_positions(components, layout_domain)
            except RuntimeError as e:
                logger.error(f"样本{sample_num:04d}布局失败：{str(e)}")
                return False

            # 4. 统一小数精度（与原数据一致）
            for comp in adjusted_comps:
                # 坐标精度
                comp["center"] = [round(float(c), self.decimal_precision["coordinates"]) for c in comp["center"]]
                # 尺寸精度
                if comp["shape"] == "rect":
                    comp["width"] = round(float(comp["width"]), self.decimal_precision["component_dimensions"])
                    comp["height"] = round(float(comp["height"]), self.decimal_precision["component_dimensions"])
                elif comp["shape"] == "circle":
                    comp["radius"] = round(float(comp["radius"]), self.decimal_precision["component_dimensions"])
                elif comp["shape"] == "capsule":
                    comp["length"] = round(float(comp["length"]), self.decimal_precision["component_dimensions"])
                    comp["width"] = round(float(comp["width"]), self.decimal_precision["component_dimensions"])
                # 功率精度
                comp["total_power"] = round(float(comp["total_power"]), self.decimal_precision["power"])
                comp["power"] = round(comp["total_power"] / self._calculate_comp_area(comp), 2)

            # 5. 温度控制（超限时调整功率）
            current_comps = adjusted_comps.copy()
            temp_grid = None
            F_grid = None
            X_grid = None
            Y_grid = None
            x_grid = None
            y_grid = None

            for temp_retry in range(self.temp_adjust_retry):
                # 求解温度场
                temp_grid, F_grid, X_grid, Y_grid, x_grid, y_grid = self._solve_temperature(
                    current_comps, layout_domain, cooling_lines, cooling_temp, kappa
                )
                max_temp = np.max(temp_grid)
                logger.debug(f"温度求解第{temp_retry + 1}次：最高温{max_temp:.2f}K（阈值{self.max_temp_threshold}K）")

                # 温度合格：跳出循环
                if max_temp <= self.max_temp_threshold + 1e-3:
                    logger.info(f"样本{sample_num:04d}温度合格：{max_temp:.2f}K ≤ {self.max_temp_threshold}K")
                    break

                # 温度超标：调整功率重试
                temp_excess = max_temp - self.max_temp_threshold
                logger.warning(
                    f"温度超标{temp_excess:.2f}K，开始调整功率（重试{temp_retry + 1}/{self.temp_adjust_retry}）")
                current_comps = self._adjust_comp_power(current_comps, temp_excess)

            # 温度调整仍失败：放弃
            if temp_grid is None or np.max(temp_grid) > self.max_temp_threshold:
                logger.error(
                    f"样本{sample_num:04d}温度调整失败："
                    f"经{self.temp_adjust_retry}次重试，最高温{np.max(temp_grid):.2f}K > {self.max_temp_threshold}K"
                )
                return False

            # 6. 生成辅助矩阵（SDF、冷却SDF）
            sdf = compute_sdf(current_comps, X_grid, Y_grid)
            cooling_sdf = compute_cooling_sdf(cooling_lines, X_grid, Y_grid)
            x_range = (np.min(x_grid), np.max(x_grid))
            y_range = (np.min(y_grid), np.max(y_grid))

            # 7. 保存样本数据（目录名与源样本编号一致）
            os.makedirs(sample_dir, exist_ok=True)

            # 保存sample_info.json
            save_info = {
                "layout_domain": layout_domain,
                "boundary_temperature": cooling_temp,
                "material_kappa": kappa,
                "component_count": len(current_comps),
                "components": current_comps,
                "cooling_lines": cooling_lines,
                "units": {
                    "length": "meter (m)",
                    "temperature": "Kelvin (K)",
                    "total_power": "Watt (W)",
                    "heat_flux": "Watt per square meter (W/m²)",
                    "thermal_conductivity": "Watt per meter Kelvin (W/(m·K))"
                }
            }
            with open(os.path.join(sample_dir, "sample_info.json"), "w", encoding="utf-8") as f:
                json.dump(save_info, f, indent=2, ensure_ascii=False)

            # 保存npy文件
            np.save(os.path.join(sample_dir, "heat_source.npy"), F_grid)
            np.save(os.path.join(sample_dir, "temperature.npy"), temp_grid)
            np.save(os.path.join(sample_dir, "sdf.npy"), sdf)
            np.save(os.path.join(sample_dir, "cooling_sdf.npy"), cooling_sdf)

            # 保存可视化图片
            plot_cooling_sdf(cooling_sdf, x_range, y_range, os.path.join(sample_dir, "cooling_sdf.png"))
            plot_layout(current_comps, layout_domain, self.mesh_size, os.path.join(sample_dir, "layout.png"))
            plot_heat_source(F_grid, layout_domain, cooling_lines, os.path.join(sample_dir, "heat_source.png"))
            plot_temperature_field(temp_grid, x_range, y_range, os.path.join(sample_dir, "temperature.png"))
            plot_sdf(sdf, x_range, y_range, os.path.join(sample_dir, "sdf.png"))

            logger.info(f"✅ 样本{sample_num:04d}生成完成，保存路径：{sample_dir}")
            return True

        except Exception as e:
            logger.error(f"❌ 样本{sample_num:04d}生成失败：{str(e)}", exc_info=True)
            return False
        finally:
            # 释放资源：日志处理器+MPI
            logger.removeHandler(handler)
            handler.close()
            if self.mpi_initialized and MPI.Is_initialized() and not MPI.Is_finalized():
                MPI.Finalize()

    # -------------------------- 主进程：任务分配+并行执行（按源样本匹配） --------------------------
    def run(self):
        """启动并行生成：主进程分配任务，子进程执行"""
        # 1. 准备任务列表（源样本编号+info路径），过滤已生成的样本
        tasks = []
        for sample_num, info_path in zip(self.src_sample_nums, self.src_info_list):
            # 检查目标目录是否已存在该样本
            target_sample_dir = os.path.join(self.target_dataset, f"sample_{sample_num:04d}")
            if not os.path.exists(target_sample_dir):
                tasks.append((sample_num, info_path))

        if len(tasks) == 0:
            logging.info("所有源样本已对应生成新样本，程序退出")
            return
        logging.info(
            f"共准备{len(tasks)}个待生成任务（源样本{self.total_src_samples}个，已生成{self.existing_count}个），将用{self.max_processes}个进程执行")

        # 2. 启动进程池执行任务
        try:
            with Pool(processes=self.max_processes) as pool:
                # 用imap_unordered：任务完成顺序不影响，效率更高
                results = list(pool.imap_unordered(self._generate_single_sample, tasks))

            # 3. 统计结果
            success_count = sum(1 for res in results if res)
            fail_count = len(results) - success_count
            logging.info(
                f"\n🎉 所有任务执行完成！\n"
                f"  源数据集总样本：{self.total_src_samples}\n"
                f"  本次待生成：{len(tasks)}，成功：{success_count}，失败：{fail_count}\n"
                f"  目标数据集累计生成：{self.existing_count + success_count}个\n"
                f"  目标数据集路径：{self.target_dataset}\n"
                f"  日志目录：{self.log_dir}"
            )
        except Exception as e:
            logging.error(f"进程池执行异常：{str(e)}", exc_info=True)
            # 紧急释放MPI资源
            if MPI.Is_initialized() and not MPI.Is_finalized():
                MPI.Finalize()


# -------------------------- 6. 主函数：初始化+启动 --------------------------
def main():
    # 1. 配置文件路径（用户可修改）
    config_path = "partial_adjust_config.yaml"

    # 2. 初始化全局日志（主进程日志）
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - MainProcess - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),  # 控制台输出
            LockedRotatingFileHandler(
                "main_generator.log",
                maxBytes=1024 * 1024 * 10,  # 10MB/文件
                backupCount=5  # 保留5个备份
            )
        ]
    )

    # 3. 启动生成器
    try:
        generator = PartialAdjustDataGenerator(config_path=config_path)
        generator.run()
    except Exception as e:
        logging.error(f"生成器初始化失败：{str(e)}", exc_info=True)
        # 释放MPI资源
        if MPI.Is_initialized() and not MPI.Is_finalized():
            MPI.Finalize()
        sys.exit(1)

# -------------------------- 入口：自动生成配置+启动 --------------------------
if __name__ == "__main__":
    # 首次运行：生成配置文件模板
    if not os.path.exists("partial_adjust_config.yaml"):
        with open("partial_adjust_config.yaml", "w", encoding="utf-8") as f:
            f.write(CONFIG_TEMPLATE)
        print("✅ 已生成配置文件：partial_adjust_config.yaml")
        print("   配置文件已默认设置源数据集路径：/data/zxr/inr/SimDriveSate/heat_dataset_new_new")
        print("   如需修改新样本保存路径，可编辑target_dataset字段，然后重新运行代码")
    else:
        # 配置文件存在：启动生成器
        main()