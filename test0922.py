import sys

# 添加温度控制 确保温度场最高温在400K 完整版代码
module_dir = "/data/zxr/inr/SimDriveSate/pythonForFenics"
samply_dir = "/data/zxr/inr/SimDriveSate/layout"
sys.path.append(module_dir)
sys.path.append(samply_dir)
import os
import json
import random
import numpy as np
from SeqLS import SeqLS  # 原布局算法
from test_fenicsx_solver_new import TemperatureFieldSolver  # 原温度场求解器
from utils import (
    plot_sdf, plot_temperature_field, plot_layout, compute_sdf,
    plot_heat_source, compute_cooling_sdf, plot_cooling_sdf
)  # 原可视化与辅助函数
import logging
from scipy.interpolate import griddata
# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class PartialAdjustGenerator:
    def __init__(self, source_dataset: str, target_dataset: str, adjust_ratio: float = 0.5,
                 max_attempts: int = 30, max_temp_threshold: float = 400.0):
        """
        初始化部分元件调整的样本生成器（含温度控制）
        :param source_dataset: 已有数据集路径（含sample_info.json）
        :param target_dataset: 新数据集保存路径
        :param adjust_ratio: 调整元件的比例（如0.5表示调整50%）
        :param max_attempts: 元件位置调整的最大尝试次数
        :param max_temp_threshold: 温度场最高温阈值（默认400K）
        """
        self.source_dataset = source_dataset
        self.target_dataset = target_dataset
        self.adjust_ratio = adjust_ratio
        self.max_attempts = max_attempts
        self.max_temp_threshold = max_temp_threshold  # 温度控制阈值
        self.temp_adjust_max_retry = 3  # 温度调整最大重试次数
        self.power_step = 0.05  # 功率调整步长（与原数据一致）
        os.makedirs(target_dataset, exist_ok=True)

        # 小数精度配置（与原数据保持一致）
        self.decimal_precision = {
            "coordinates": 3,
            "component_dimensions": 3,
            "power": 2  # 功率保留2位小数
        }
        # 原数据功率范围（从配置推导，与原有逻辑一致）
        self.power_ranges = {
            "low": {"min": 5.0, "max": 20.0},
            "high": {"min": 30.0, "max": 50.0}
        }
        logger.info(
            f"初始化完成：\n"
            f"  源数据集→目标数据集：{source_dataset}→{target_dataset}\n"
            f"  调整比例：{adjust_ratio}，布局尝试次数：{max_attempts}\n"
            f"  温度控制：最高温≤{max_temp_threshold}K，功率调整步长：{self.power_step}W"
        )

    def _get_component_bbox(self, comp: dict, layout_domain: tuple, overlap_threshold: float) -> tuple:
        """计算元件的边界框（用于重叠检测）"""
        cx, cy = comp["center"]
        shape = comp["shape"]
        threshold = overlap_threshold / 2  # 边界扩展量，避免浮点误差

        if shape == "rect":
            w, h = comp["width"], comp["height"]
            return (
                cx - w / 2 - threshold, cy - h / 2 - threshold,
                cx + w / 2 + threshold, cy + h / 2 + threshold
            )
        elif shape == "circle":
            r = comp["radius"]
            return (
                cx - r - threshold, cy - r - threshold,
                cx + r + threshold, cy + r + threshold
            )
        elif shape == "capsule":
            length, width = comp["length"], comp["width"]
            r = width / 2
            return (
                cx - length / 2 - r - threshold, cy - r - threshold,
                cx + length / 2 + r + threshold, cy + r + threshold
            )
        else:
            return (cx - 0.05, cy - 0.05, cx + 0.05, cy + 0.05)

    def _check_overlap(self, comp1: dict, comp2: dict, layout_domain: tuple, overlap_threshold: float) -> bool:
        """检测两个元件是否重叠"""
        bbox1 = self._get_component_bbox(comp1, layout_domain, overlap_threshold)
        bbox2 = self._get_component_bbox(comp2, layout_domain, overlap_threshold)

        # 边界框无重叠的四种情况
        if bbox1[2] < bbox2[0] or bbox2[2] < bbox1[0]:
            return False
        if bbox1[3] < bbox2[1] or bbox2[3] < bbox1[1]:
            return False
        return True  # 存在重叠

    def _adjust_component_positions(self, components: list, layout_domain: tuple,
                                    overlap_threshold: float = 0.004) -> list:
        """调整指定比例的元件位置（增加重试机制，解决布局失败）"""
        num_components = len(components)
        num_to_adjust = max(1, int(num_components * self.adjust_ratio))
        layout_retry_count = 0  # 布局重试计数器
        max_layout_retry = 3  # 布局最大重试次数

        while layout_retry_count < max_layout_retry:
            # 每次重试重新随机选择待调整元件
            indices_to_adjust = random.sample(range(num_components), num_to_adjust)
            logger.debug(
                f"布局第{layout_retry_count + 1}次尝试：\n"
                f"  待调整元件索引：{indices_to_adjust}\n"
                f"  布局尝试次数：{self.max_attempts + layout_retry_count * 20}"  # 每次重试增加20次尝试
            )

            # 构造布局列表：待调整元件移除center，固定元件保留center
            components_for_layout = []
            for i, comp in enumerate(components):
                comp_copy = comp.copy()
                if i in indices_to_adjust:
                    comp_copy.pop("center", None)  # 安全删除center（避免KeyError）
                components_for_layout.append(comp_copy)

            # 调用SeqLS布局（动态增加尝试次数）
            seq_ls = SeqLS(layout_domain, (256, 256))
            placed_components = seq_ls.layout_sampling(
                components=components_for_layout,
                max_sampling_attempts=self.max_attempts + layout_retry_count * 20
            )

            # 布局成功：返回结果
            if len(placed_components) == num_components:
                logger.debug(f"布局成功！共{len(placed_components)}/{num_components}个元件")
                return placed_components

            # 布局失败：重试
            layout_retry_count += 1
            logger.warning(
                f"布局第{layout_retry_count}次失败：\n"
                f"  目标元件数：{num_components}，实际布局数：{len(placed_components)}"
            )

        # 多次重试后仍失败：抛出异常由上层处理
        raise RuntimeError(
            f"经{max_layout_retry}次布局重试仍失败，"
            f"目标{num_components}个元件，最后一次仅布局{len(placed_components)}个"
        )

    def _classify_component_power(self, comp: dict) -> str:
        """分类元件功率类型（低功率/高功率）"""
        total_power = comp["total_power"]
        if self.power_ranges["low"]["min"] <= total_power <= self.power_ranges["low"]["max"]:
            return "low"
        elif self.power_ranges["high"]["min"] <= total_power <= self.power_ranges["high"]["max"]:
            return "high"
        else:
            raise ValueError(
                f"元件ID{comp['id']}功率{total_power}W超出范围！\n"
                f"  低功率：{self.power_ranges['low']}W，高功率：{self.power_ranges['high']}W"
            )

    def _adjust_component_power(self, components: list, temp_excess: float) -> list:
        """温度超限时调整元件功率（确保不超功率范围，且为0.05倍数）"""
        adjusted_components = [comp.copy() for comp in components]
        # 优先调整高功率元件（对温度影响更大）
        high_power_comps = [i for i, comp in enumerate(adjusted_components)
                            if self._classify_component_power(comp) == "high"]
        low_power_comps = [i for i, comp in enumerate(adjusted_components)
                           if self._classify_component_power(comp) == "low"]
        target_comps = high_power_comps if high_power_comps else low_power_comps

        # 计算需要调整的功率幅度（温度超额越大，调整幅度越大）
        power_adjust_amount = min(
            self.power_step * 2,  # 单次最大调整2个步长
            self.power_step * (1 + int(temp_excess / 20))  # 温度每超20K多调1个步长
        )
        power_adjust_amount = round(power_adjust_amount, self.decimal_precision["power"])

        # 调整目标元件功率
        for i in target_comps[:3]:  # 每次调整最多3个元件（避免功率过低）
            comp = adjusted_components[i]
            current_power = comp["total_power"]
            new_power = current_power - power_adjust_amount

            # 确保调整后功率仍在对应范围
            power_type = self._classify_component_power(comp)
            if new_power < self.power_ranges[power_type]["min"]:
                new_power = self.power_ranges[power_type]["min"]  # 不低于最小功率
            new_power = round(new_power / self.power_step) * self.power_step  # 确保是0.05倍数

            # 更新功率相关字段
            comp["total_power"] = new_power
            comp["power"] = new_power / comp["area"]  # 重新计算功率密度
            logger.debug(
                f"调整元件ID{comp['id']}功率：\n"
                f"  原功率：{current_power}W → 新功率：{new_power}W（类型：{power_type}）"
            )

        return adjusted_components

    def _generate_source_matrix(self, components: list, mesh_size: tuple, layout_domain: tuple,
                                tolerance: float = 1e-8) -> np.ndarray:
        """生成热源矩阵（复用原逻辑，确保与原数据格式一致）"""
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
                else:  # rotation == 90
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
                continue  # 未知形状跳过

            source_matrix[mask] = power
        source_matrix[source_matrix < 0] = 0
        return source_matrix

    def _solve_temperature(self, components: list, layout_domain: tuple, cooling_lines: list,
                           cooling_temp: float, kappa: float) -> tuple:
        """单独封装温度求解逻辑（便于温度调整重试）"""
        # 初始化求解器
        temp_solver = TemperatureFieldSolver(
            layout_domain=layout_domain,
            mesh_size=(256, 256),
            u0=cooling_temp,
            tolerance=1e-8,
            kappa=kappa
        )
        temp_solver.set_boundary_conditions([line["endpoints"] for line in cooling_lines])

        # 生成热源矩阵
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
        temp_solver.generate_source_matrix(heat_sources)

        # 求解温度场
        u_sol, func_space = temp_solver.solve()
        dof_coords = func_space.tabulate_dof_coordinates()
        x_dof, y_dof = dof_coords[:, 0], dof_coords[:, 1]
        solution_values = u_sol.x.array

        # 插值为网格矩阵
        x_step, y_step = layout_domain[0] / 256, layout_domain[1] / 256
        x_grid = np.linspace(x_step / 2, layout_domain[0] - x_step / 2, 256)
        y_grid = np.linspace(y_step / 2, layout_domain[1] - y_step / 2, 256)
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='xy')
        temp_grid = griddata((x_dof, y_dof), solution_values, (X_grid, Y_grid), method='cubic')
        temp_grid[np.isnan(temp_grid)] = cooling_temp  # 填充边界温度

        # 生成热源矩阵（用于保存）
        F_grid = self._generate_source_matrix(
            components=components,
            mesh_size=(256, 256),
            layout_domain=layout_domain
        )
        return temp_grid, F_grid, x_grid, y_grid, X_grid, Y_grid

    def _process_single_sample(self, sample_info: dict, sample_idx: int) -> bool:
        """处理单个已有样本：调整元件位置 + 温度控制 + 保存数据"""
        try:
            # 提取原始样本核心参数
            layout_domain = sample_info["layout_domain"]
            components = sample_info["components"]
            cooling_lines = sample_info["cooling_lines"]
            cooling_temp = sample_info["boundary_temperature"]
            kappa = sample_info["material_kappa"]
            sample_num = sample_idx + 1
            logger.info(f"开始处理样本 {sample_num}：布局域{layout_domain}，边界温度{cooling_temp}K")

            # 步骤1：调整部分元件位置（带重试机制）
            try:
                adjusted_components = self._adjust_component_positions(components, layout_domain)
            except RuntimeError as e:
                logger.warning(f"样本{sample_num}布局失败：{str(e)}，跳过该样本")
                return False

            # 步骤2：统一小数精度（与原数据一致）
            for comp in adjusted_components:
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
                    comp["rotation"] = int(comp["rotation"])
                # 功率精度
                comp["total_power"] = round(float(comp["total_power"]), self.decimal_precision["power"])
                comp["power"] = round(comp["total_power"] / comp["area"], 2)

            # 步骤3：温度控制（超限时调整功率）
            current_components = adjusted_components.copy()
            temp_retry_count = 0
            temp_grid = None
            F_grid = None
            x_grid = None
            y_grid = None

            while temp_retry_count < self.temp_adjust_max_retry:
                # 求解温度场
                temp_grid, F_grid, x_grid, y_grid, X_grid, Y_grid = self._solve_temperature(
                    components=current_components,
                    layout_domain=layout_domain,
                    cooling_lines=cooling_lines,
                    cooling_temp=cooling_temp,
                    kappa=kappa
                )
                max_temp = np.max(temp_grid)
                logger.debug(
                    f"温度求解第{temp_retry_count + 1}次：最高温{max_temp:.2f}K（阈值{self.max_temp_threshold}K）")

                # 温度符合要求：跳出循环
                if max_temp <= self.max_temp_threshold + 1e-3:  # 允许微小浮点误差
                    logger.info(f"样本{sample_num}温度合格：最高温{max_temp:.2f}K ≤ {self.max_temp_threshold}K")
                    break

                # 温度超标：调整功率后重试
                temp_excess = max_temp - self.max_temp_threshold
                logger.warning(
                    f"样本{sample_num}温度超标：\n"
                    f"  最高温{max_temp:.2f}K，超出阈值{temp_excess:.2f}K，开始调整功率"
                )
                current_components = self._adjust_component_power(current_components, temp_excess)
                temp_retry_count += 1

            # 温度调整仍失败：跳过样本
            if temp_retry_count >= self.temp_adjust_max_retry and np.max(temp_grid) > self.max_temp_threshold:
                logger.error(
                    f"样本{sample_num}温度调整失败：\n"
                    f"  经{self.temp_adjust_max_retry}次重试，最高温仍为{np.max(temp_grid):.2f}K > {self.max_temp_threshold}K"
                )
                return False

            # 步骤4：生成辅助矩阵（SDF、冷却SDF）
            sdf = compute_sdf(current_components, X_grid, Y_grid)
            cooling_sdf = compute_cooling_sdf(cooling_lines, X_grid, Y_grid)
            x_range = (np.min(x_grid), np.max(x_grid))
            y_range = (np.min(y_grid), np.max(y_grid))

            # 步骤5：保存样本数据（与原格式一致）
            sample_dir = os.path.join(self.target_dataset, f"sample_{sample_num:04d}")
            os.makedirs(sample_dir, exist_ok=True)

            # 保存sample_info.json
            integrated_info = {
                "layout_domain": layout_domain,
                "boundary_temperature": cooling_temp,
                "material_kappa": kappa,
                "component_count": len(current_components),
                "components": current_components,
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
                json.dump(integrated_info, f, indent=2, ensure_ascii=False)

            # 保存npy文件
            np.save(os.path.join(sample_dir, "heat_source.npy"), F_grid.astype(np.float32))
            np.save(os.path.join(sample_dir, "temperature.npy"), temp_grid.astype(np.float32))
            np.save(os.path.join(sample_dir, "sdf.npy"), sdf.astype(np.float32))
            np.save(os.path.join(sample_dir, "cooling_sdf.npy"), cooling_sdf.astype(np.float32))

            # 保存可视化图片
            plot_cooling_sdf(
                sdf_matrix=cooling_sdf,
                x_range=x_range,
                y_range=y_range,
                save_path=os.path.join(sample_dir, "cooling_sdf.png")
            )
            plot_layout(
                components=current_components,
                layout_domain=layout_domain,
                mesh_size=(256, 256),
                save_path=os.path.join(sample_dir, "layout.png")
            )
            plot_heat_source(
                source_matrix=F_grid,
                layout_domain=layout_domain,
                cooling_lines=cooling_lines,
                save_path=os.path.join(sample_dir, "heat_source.png")
            )
            plot_temperature_field(
                temp_matrix=temp_grid,
                x_range=x_range,
                y_range=y_range,
                save_path=os.path.join(sample_dir, "temperature.png")
            )
            plot_sdf(
                sdf_matrix=sdf,
                x_range=x_range,
                y_range=y_range,
                save_path=os.path.join(sample_dir, "sdf.png")
            )

            logger.info(f"✅ 样本{sample_num}生成完成，保存路径：{sample_dir}")
            return True

        except Exception as e:
            logger.error(f"❌ 样本{sample_idx + 1}处理失败: {str(e)}", exc_info=True)
            return False

    def generate_adjusted_samples(self, num_samples: int = None):
        """遍历源数据集，批量生成调整后的样本"""
        sample_idx = 0
        success_count = 0
        # 遍历源数据集所有sample_info.json
        for root, _, files in os.walk(self.source_dataset):
            for file in files:
                if file == "sample_info.json":
                    json_path = os.path.join(root, file)
                    try:
                        # 读取原始样本信息
                        with open(json_path, "r", encoding="utf-8") as f:
                            sample_info = json.load(f)
                        # 处理样本
                        success = self._process_single_sample(sample_info, sample_idx)
                        if success:
                            success_count += 1
                        # 测试模式：达到目标数量后停止
                        if num_samples is not None and success_count >= num_samples:
                            logger.info(f"测试模式完成：已生成{success_count}/{num_samples}个合格样本")
                            return
                        sample_idx += 1
                    except Exception as e:
                        logger.error(f"读取样本 {json_path} 失败: {str(e)}", exc_info=True)
                        sample_idx += 1
                        continue

        logger.info(
            f"🎉 所有样本处理完成！\n"
            f"  总处理样本数：{sample_idx}\n"
            f"  成功生成数：{success_count}\n"
            f"  新数据集路径：{self.target_dataset}"
        )


if __name__ == "__main__":
    # ====================== 配置参数 ======================
    SOURCE_DATASET = "./heat_dataset_new_new"  # 已有数据集路径
    TARGET_DATASET = "./heat_0922"  # 新数据集保存路径
    ADJUST_RATIO = 0.5  # 调整50%的元件
    MAX_ATTEMPTS = 500  # 初始布局尝试次数
    NUM_SAMPLES = 2  # 测试模式：生成5个样本；全量生成可设为None
    MAX_TEMP_THRESHOLD = 400.0  # 最高温度阈值（400K）

    # ====================== 执行生成 ======================
    generator = PartialAdjustGenerator(
        source_dataset=SOURCE_DATASET,
        target_dataset=TARGET_DATASET,
        adjust_ratio=ADJUST_RATIO,
        max_attempts=MAX_ATTEMPTS,
        max_temp_threshold=MAX_TEMP_THRESHOLD
    )
    generator.generate_adjusted_samples(num_samples=NUM_SAMPLES)