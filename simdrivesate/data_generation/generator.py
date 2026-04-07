"""
数据生成器主类

支持三阶段独立运行的数据生成：
1. 布局生成阶段
2. 温度场计算阶段  
3. 后处理和可视化阶段
"""

import os
import sys
import json
import logging
import multiprocessing
import random
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from pathlib import Path
import tempfile

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from simdrivesate.layout import SeqLS, LayoutConfig
from simdrivesate.utils.visualization import visualize_layout
# from simdrivesate.solver import TemperatureFieldSolver, SolverConfig as SolverConfigBase, HeatSource, BoundaryCondition
from .interfaces import (
    DataGenerationConfig, DataGenerationResult, LayoutResult, TemperatureResult,
    GenerationStage
)
from simdrivesate.layout import SampleDefinition
logger = logging.getLogger(__name__)


class DataGenerator:
    """数据生成器主类"""
    
    def __init__(self, config: DataGenerationConfig):
        """
        初始化数据生成器
        
        Args:
            config: 数据生成配置
        """
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建输出目录（简化结构：直接在根目录下创建样本文件夹）
        self.samples_dir = self.output_dir / "samples"
        self.samples_dir.mkdir(exist_ok=True)
        
        # 设置随机种子
        random.seed()
        np.random.seed()
        
        logger.info(f"数据生成器初始化完成，输出目录: {self.output_dir}")
        logger.info(f"启用阶段: {[stage.value for stage in config.enabled_stages]}")
    
    def generate_all(self) -> List[DataGenerationResult]:
        """
        生成所有样本（完整流程）
        
        Returns:
            生成结果列表
        """
        logger.info(f"开始生成 {self.config.num_samples} 个样本")
        
        # 确定并行进程数
        num_processes = self._get_num_processes()
        logger.info(f"使用 {num_processes} 个进程并行处理")
        
        # 生成样本索引
        sample_indices = list(range(self.config.num_samples))
        
        if num_processes == 1:
            # 单进程处理
            results = []
            for sample_idx in sample_indices:
                result = self._generate_single_sample(sample_idx)
                results.append(result)
        else:
            # 多进程处理
            with multiprocessing.Pool(processes=num_processes) as pool:
                results = pool.map(self._generate_single_sample, sample_indices)
        
        # 统计结果
        successful = sum(1 for r in results if r.success)
        logger.info(f"生成完成: {successful}/{len(results)} 个样本成功")
        
        return results
    
    def generate_layouts(self) -> List[LayoutResult]:
        """
        阶段1：批量生成布局
        
        Returns:
            布局结果列表
        """
        if GenerationStage.LAYOUT not in self.config.enabled_stages:
            logger.warning("布局生成阶段未启用")
            return []
        
        logger.info(f"开始生成 {self.config.num_samples} 个布局")
        
        num_processes = self._get_num_processes()
        sample_indices = list(range(self.config.num_samples))
        
        if num_processes == 1:
            results = []
            for sample_idx in sample_indices:
                result = self._generate_single_layout(sample_idx)
                results.append(result)
        else:
            with multiprocessing.Pool(processes=num_processes) as pool:
                results = pool.map(self._generate_single_layout, sample_indices)
        
        successful = sum(1 for r in results if r.success)
        logger.info(f"布局生成完成: {successful}/{len(results)} 个布局成功")
        
        return results
    
    def generate_temperatures(self) -> List[TemperatureResult]:
        """
        阶段2：批量计算温度场
        
        Returns:
            温度场结果列表
        """      
        if GenerationStage.TEMPERATURE not in self.config.enabled_stages:
            logger.warning("温度场计算阶段未启用")
            return []
        
        # 查找已生成的布局文件
        layout_files = list(self.samples_dir.glob("sample_*/layout_*.json"))
        if not layout_files:
            logger.error("未找到布局文件，请先运行布局生成阶段")
            return []
        
        logger.info(f"开始计算 {len(layout_files)} 个温度场")
        
        num_processes = self._get_num_processes()
        
        if num_processes == 1:
            results = []
            for layout_file in layout_files:
                result = self._generate_single_temperature(layout_file)
                results.append(result)
        else:
            with multiprocessing.Pool(processes=num_processes) as pool:
                results = pool.map(self._generate_single_temperature, layout_files)
        
        successful = sum(1 for r in results if r.success)
        logger.info(f"温度场计算完成: {successful}/{len(results)} 个温度场成功")
        
        return results
    
    def postprocess_samples(self) -> List[DataGenerationResult]:
        """
        阶段3：批量后处理和可视化
        
        Returns:
            完整结果列表
        """
        if GenerationStage.POSTPROCESS not in self.config.enabled_stages:
            logger.warning("后处理阶段未启用")
            return []
        
        # 查找已生成的温度场文件
        temperature_files = list(self.samples_dir.glob("sample_*/temperature_*.json"))
        if not temperature_files:
            logger.error("未找到温度场文件，请先运行温度场计算阶段")
            return []
        
        logger.info(f"开始后处理 {len(temperature_files)} 个样本")
        
        num_processes = self._get_num_processes()
        
        if num_processes == 1:
            results = []
            for temp_file in temperature_files:
                result = self._postprocess_single_sample(temp_file)
                results.append(result)
        else:
            with multiprocessing.Pool(processes=num_processes) as pool:
                results = pool.map(self._postprocess_single_sample, temperature_files)
        
        successful = sum(1 for r in results if r.success)
        logger.info(f"后处理完成: {successful}/{len(results)} 个样本成功")
        
        return results
    
    def _generate_single_sample(self, sample_idx: int) -> DataGenerationResult:
        """生成单个样本（完整流程）"""
        try:
            # 阶段1：生成布局
            layout_result = self._generate_single_layout(sample_idx)
            if not layout_result.success:
                return DataGenerationResult(
                    sample_id=sample_idx,
                    success=False,
                    message=f"布局生成失败: {layout_result.message}"
                )
            
            # 阶段2：计算温度场
            layout_file = self.samples_dir / f"sample_{sample_idx:04d}" / f"layout_{sample_idx:04d}.json"
            temperature_result = self._generate_single_temperature(layout_file)
            if not temperature_result.success:
                return DataGenerationResult(
                    sample_id=sample_idx,
                    success=False,
                    message=f"温度场计算失败: {temperature_result.message}",
                    layout_result=layout_result
                )
            
            # 阶段3：后处理
            temp_file = self.samples_dir / f"sample_{sample_idx:04d}" / f"temperature_{sample_idx:04d}.json"
            final_result = self._postprocess_single_sample(temp_file)
            final_result.layout_result = layout_result
            final_result.temperature_result = temperature_result
            
            return final_result
            
        except Exception as e:
            logger.error(f"样本 {sample_idx} 生成失败: {str(e)}")
            return DataGenerationResult(
                sample_id=sample_idx,
                success=False,
                message=f"生成失败: {str(e)}"
            )
    
    def _generate_single_layout(self, sample_idx: int) -> LayoutResult:
        """生成单个布局"""
        # 生成元件
        components = self._generate_components(sample_idx)
        
        # 计算布局域
        layout_domain = self._calculate_layout_domain(components)
        
        # 生成散热线
        cooling_lines = self._generate_cooling_lines(layout_domain)
        
        # 执行布局
        layout_config = LayoutConfig(
            layout_domain=layout_domain,
            mesh_size=self.config.solver.mesh_size,
            tolerance=self.config.component.tolerance,
            max_sampling_attempts=self.config.component.max_sampling_attempts,
            require_all_components=False  # 默认要求所有元件都布局成功
        )
        
        seq_ls = SeqLS(layout_config)
        layout_result = seq_ls.layout(components)
        
        if layout_result.success:
            # 转换ComponentSpec对象为字典
            components_dict = []
            for comp in layout_result.components:
                if hasattr(comp, 'to_dict'):
                    components_dict.append(comp.to_dict())
                else:
                    components_dict.append(comp)
            
            # 保存布局结果
            layout_data = LayoutResult(
                sample_id=sample_idx,
                success=True,
                message=f"布局生成成功: {layout_result.message}",
                layout_domain=layout_domain,
                components=components_dict,
                cooling_lines=cooling_lines,
                all_placed=layout_result.all_placed
            )
            
            # 创建样本目录
            sample_dir = self.samples_dir / f"sample_{sample_idx:04d}"
            sample_dir.mkdir(exist_ok=True)
            
            # 保存布局结果
            layout_file = sample_dir / f"layout_{sample_idx:04d}.json"
            layout_data.to_json(str(layout_file))
            
            # 保存完整的样本定义（包含求解器参数）
            try:
                # 生成随机求解器参数
                boundary_temp = random.uniform(
                    self.config.solver.boundary_temperature_range[0],
                    self.config.solver.boundary_temperature_range[1]
                )
                thermal_cond = random.uniform(
                    self.config.solver.thermal_conductivity_range[0],
                    self.config.solver.thermal_conductivity_range[1]
                )
                
                # 创建完整的样本定义
                sample_def = SampleDefinition(
                    sample_id=sample_idx,
                    layout_domain=layout_domain,
                    components=components_dict,
                    cooling_lines=cooling_lines,
                    solver_config={
                        "mesh_size": list(self.config.solver.mesh_size),
                        "boundary_temperature": boundary_temp,
                        "thermal_conductivity": thermal_cond,
                        "numerical_tolerance": self.config.solver.numerical_tolerance
                    }
                )
                
                # 保存样本定义到样本目录
                sample_def.to_json(str(sample_dir / "sample_definition.json"))
                
                logger.info(f"Sample {sample_idx}: Saved complete definition "
                            f"(T={boundary_temp:.2f}K, kappa={thermal_cond:.3f}W/(m·K))")
            except Exception as e:
                logger.error(f"Sample {sample_idx}: Failed to save sample definition: {e}")
            return layout_data
        
        else:
            return LayoutResult(
                sample_id=sample_idx,
                success=False,
                message=f"布局失败: {layout_result.message}",
                layout_domain=layout_domain,
                components=[],
                cooling_lines=[]
            )
            
    
    def _generate_single_temperature(self, layout_file: Path) -> TemperatureResult:
        """计算单个温度场"""
        
        # 延迟导入 solver，避免在主进程中初始化 MPI
        from simdrivesate.solver import TemperatureFieldSolver, SolverConfig as SolverConfigBase, HeatSource, BoundaryCondition
            
        try:
            # 加载布局数据
            layout_data = LayoutResult.from_json(str(layout_file))
            if not layout_data.success:
                return TemperatureResult(
                    sample_id=layout_data.sample_id,
                    success=False,
                    message="布局数据无效",
                    boundary_temperature=0.0,
                    thermal_conductivity=0.0,
                    temperature_field=[],
                    heat_source_matrix=[],
                    max_temperature=0.0,
                    min_temperature=0.0,
                    avg_temperature=0.0
                )
            
            # 从 sample_definition.json 读取已确定的参数
            sample_dir_for_json = layout_file.parent
            json_file = sample_dir_for_json / "sample_definition.json"
            
            if json_file.exists():
                # 从JSON读取参数
                sample_def = SampleDefinition.from_json(str(json_file))
                boundary_temp = sample_def.solver_config["boundary_temperature"]
                thermal_cond = sample_def.solver_config["thermal_conductivity"]
                logger.info(f"Sample {layout_data.sample_id}: Loaded solver params from JSON "
                            f"(T={boundary_temp:.2f}K, kappa={thermal_cond:.3f}W/(m·K))")
            else:
                # 兼容：如果JSON不存在，回退到随机生成
                logger.warning(f"Sample {layout_data.sample_id}: sample_definition.json not found, using random params")
                boundary_temp = random.uniform(
                    self.config.solver.boundary_temperature_range[0],
                    self.config.solver.boundary_temperature_range[1]
                )
                thermal_cond = random.uniform(
                    self.config.solver.thermal_conductivity_range[0],
                    self.config.solver.thermal_conductivity_range[1]
                )
            
            # 创建求解器配置
            solver_config = SolverConfigBase(
                layout_domain=layout_data.layout_domain,
                mesh_size=self.config.solver.mesh_size,
                boundary_temperature=boundary_temp,
                thermal_conductivity=thermal_cond,
                tolerance=self.config.solver.numerical_tolerance
            )
            
            # 创建热源
            heat_sources = []
            for comp in layout_data.components:
                heat_source = HeatSource(
                    id=comp['id'],
                    shape=comp['shape'],
                    center=comp['center'],
                    power=comp['power']
                )
                
                # 添加形状特定参数
                if comp['shape'] == 'rect':
                    heat_source.width = comp['width']
                    heat_source.height = comp['height']
                elif comp['shape'] == 'circle':
                    heat_source.radius = comp['radius']
                elif comp['shape'] == 'capsule':
                    heat_source.length = comp['length']
                    heat_source.width = comp['width']
                    heat_source.rotation = comp.get('rotation', 0)
                
                heat_sources.append(heat_source)
            
            # 创建边界条件
            boundary_conditions = []
            for line in layout_data.cooling_lines:
                bc = BoundaryCondition(
                    endpoints=line['endpoints'],
                    temperature=boundary_temp
                )
                boundary_conditions.append(bc)
            
            # 求解温度场
            solver = TemperatureFieldSolver(solver_config)
            solver.set_boundary_conditions(boundary_conditions)
            result = solver.solve(heat_sources)
            
            if result.success:
                # 保存温度场结果
                # 转换numpy数组为Python列表
                temp_field = result.temperature_field.tolist() if hasattr(result.temperature_field, 'tolist') else result.temperature_field
                source_matrix = getattr(result, 'source_matrix', [])
                if hasattr(source_matrix, 'tolist'):
                    source_matrix = source_matrix.tolist()
                
                temp_data = TemperatureResult(
                    sample_id=layout_data.sample_id,
                    success=True,
                    message="温度场计算成功",
                    boundary_temperature=boundary_temp,
                    thermal_conductivity=thermal_cond,
                    temperature_field=temp_field,
                    heat_source_matrix=source_matrix,
                    max_temperature=result.max_temperature,
                    min_temperature=result.min_temperature,
                    avg_temperature=result.average_temperature
                )
                
                # 保存到样本目录
                sample_dir = self.samples_dir / f"sample_{layout_data.sample_id:04d}"
                temp_file = sample_dir / f"temperature_{layout_data.sample_id:04d}.json"
                temp_data.to_json(str(temp_file))
                
                return temp_data
            else:
                return TemperatureResult(
                    sample_id=layout_data.sample_id,
                    success=False,
                    message=f"温度场计算失败: {result.message}",
                    boundary_temperature=boundary_temp,
                    thermal_conductivity=thermal_cond,
                    temperature_field=[],
                    heat_source_matrix=[],
                    max_temperature=0.0,
                    min_temperature=0.0,
                    avg_temperature=0.0
                )
                
        except Exception as e:
            logger.error(f"温度场计算失败 {layout_file}: {str(e)}")
            return TemperatureResult(
                sample_id=0,
                success=False,
                message=f"温度场计算失败: {str(e)}",
                boundary_temperature=0.0,
                thermal_conductivity=0.0,
                temperature_field=[],
                heat_source_matrix=[],
                max_temperature=0.0,
                min_temperature=0.0,
                avg_temperature=0.0
            )
    
    def _postprocess_single_sample(self, temp_file: Path) -> DataGenerationResult:
        """后处理单个样本"""
        try:
            # 加载温度场数据
            temp_data = TemperatureResult.from_json(str(temp_file))
            if not temp_data.success:
                return DataGenerationResult(
                    sample_id=temp_data.sample_id,
                    success=False,
                    message="温度场数据无效"
                )
            
            # 加载对应的布局数据
            layout_file = temp_file.parent / f"layout_{temp_data.sample_id:04d}.json"
            if not layout_file.exists():
                return DataGenerationResult(
                    sample_id=temp_data.sample_id,
                    success=False,
                    message="对应的布局文件不存在"
                )
            
            layout_data = LayoutResult.from_json(str(layout_file))
            
            # 使用现有的样本目录
            sample_dir = temp_file.parent
            
            # 保存完整数据
            sample_info = {
                "sample_id": temp_data.sample_id,
                "layout_domain": layout_data.layout_domain,
                "boundary_temperature": temp_data.boundary_temperature,
                "thermal_conductivity": temp_data.thermal_conductivity,
                "component_count": len(layout_data.components),
                "components": layout_data.components,
                "cooling_lines": layout_data.cooling_lines,
                "temperature_stats": {
                    "max_temperature": temp_data.max_temperature,
                    "min_temperature": temp_data.min_temperature,
                    "avg_temperature": temp_data.avg_temperature
                },
                "units": {
                    "length": "meter (m)",
                    "temperature": "Kelvin (K)",
                    "power": "Watt (W)",
                    "thermal_conductivity": "Watt per meter Kelvin (W/(m·K))"
                }
            }
            
            # 保存JSON信息
            info_file = sample_dir / "sample_info.json"
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(sample_info, f, indent=2, ensure_ascii=False)
            
            # 保存NumPy数组（默认仅保存温度；热源矩阵的持久化由前处理负责）
            np.save(sample_dir / "temperature.npy", np.array(temp_data.temperature_field))
            
            
            # 生成预处理数据（SDF、坐标网格等）
            try:
                from simdrivesate.utils.postprocessing import preprocess_sample_from_json
                
                # 使用sample_definition.json进行预处理
                sample_def_file = sample_dir / "sample_definition.json"
                if sample_def_file.exists():
                    preprocess_sample_from_json(
                        json_path=str(sample_def_file),
                        output_dir=str(sample_dir),
                        gen_component_sdf=True,
                        gen_cooling_sdf=True,
                        gen_coords=True,
                        coord_origin="left_bottom",
                        num_sdf_channels=self.config.num_sdf_channels
                    )
                    logger.info(f"预处理完成: sample_{temp_data.sample_id:04d}")
                else:
                    logger.warning(f"缺少sample_definition.json: {sample_def_file}")
            except Exception as e:
                logger.warning(f"预处理失败: {str(e)}")
            
            # 生成可视化图像（如果有可视化模块）
            try:
                self._generate_visualizations(sample_dir, layout_data, temp_data)
            except Exception as e:
                logger.warning(f"可视化生成失败: {str(e)}")
            
            output_files = [
                str(info_file),
                str(sample_dir / "temperature.npy"),
                str(sample_dir / "heat_source.npy")
            ]
            
            return DataGenerationResult(
                sample_id=temp_data.sample_id,
                success=True,
                message="后处理完成",
                output_files=output_files
            )
            
        except Exception as e:
            logger.error(f"后处理失败 {temp_file}: {str(e)}")
            return DataGenerationResult(
                sample_id=0,
                success=False,
                message=f"后处理失败: {str(e)}"
            )
    
    def _generate_components(self, sample_idx: int) -> List[Dict[str, Any]]:
        """生成元件列表"""
        # 确定元件数量
        min_comp = self.config.component.component_num.min
        max_comp = self.config.component.component_num.max
        num_components = random.randint(min_comp, max_comp)
        
        components = []
        for i in range(num_components):
            # 选择形状
            shape = random.choices(
                self.config.component.component_shape.shapes,
                weights=self.config.component.component_shape.shape_probs
            )[0]
            
            comp = {"id": i, "shape": shape}
            
            # 生成形状参数
            if shape == "rect":
                comp["width"] = round(random.uniform(*self.config.component.component_shape.rect_width_range), 
                                    self.config.decimal_precision.dimensions)
                comp["height"] = round(random.uniform(*self.config.component.component_shape.rect_height_range), 
                                     self.config.decimal_precision.dimensions)
            elif shape == "circle":
                comp["radius"] = round(random.uniform(*self.config.component.component_shape.circle_radius_range), 
                                     self.config.decimal_precision.dimensions)
            elif shape == "capsule":
                comp["length"] = round(random.uniform(*self.config.component.component_shape.capsule_length_range), 
                                     self.config.decimal_precision.dimensions)
                comp["width"] = round(random.uniform(*self.config.component.component_shape.capsule_width_range), 
                                    self.config.decimal_precision.dimensions)
                comp["rotation"] = random.choice([0, 90])
            
            # 生成总功率（简化：两个连续区间 + 高功率概率）
            if random.random() < self.config.component.component_power.high_power_prob:
                pr_min, pr_max = self.config.component.component_power.power_high_range
            else:
                pr_min, pr_max = self.config.component.component_power.power_low_range
            total_power = round(random.uniform(pr_min, pr_max), self.config.decimal_precision.power)
            
            # 计算元件面积
            if shape == "rect":
                area = comp["width"] * comp["height"]
            elif shape == "circle":
                area = np.pi * comp["radius"] ** 2
            elif shape == "capsule":
                radius = comp["width"] / 2
                rect_len = comp["length"] - comp["width"]
                area = rect_len * comp["width"] + np.pi * radius ** 2
            
            # 计算功率密度
            power_density = total_power / area
            
            # 存储到JSON（注意字段映射）
            comp["power"] = round(power_density, self.config.decimal_precision.power)  # 功率密度
            comp["total_power"] = round(total_power, self.config.decimal_precision.power)  # 总功率
            
            components.append(comp)
        
        return components
    
    def _calculate_layout_domain(self, components: List[Dict[str, Any]]) -> Tuple[float, float]:
        """计算布局域尺寸（支持优先面积占比或边长）"""
        # 计算元件总面积
        total_area = 0.0
        for comp in components:
            if comp["shape"] == "rect":
                area = comp["width"] * comp["height"]
            elif comp["shape"] == "circle":
                area = np.pi * comp["radius"] ** 2
            elif comp["shape"] == "capsule":
                radius = comp["width"] / 2
                rect_len = comp["length"] - comp["width"]
                area = rect_len * comp["width"] + np.pi * radius ** 2
            total_area += area
            
        priority = getattr(self.config.domain, 'size_priority', 'area_ratio')
        min_side = self.config.domain.min
        max_side = self.config.domain.max
        step = self.config.domain.step
        candidates = np.arange(min_side, max_side + step/2, step)
        if priority == 'side_length':
            # 先采样边长
            side = random.uniform(min_side, max_side)
            side = candidates[np.argmin(np.abs(candidates - side))]
            return (side, side)
        else:
            # 先采样面积占比，再反推边长
            area_ratio = random.uniform(*self.config.domain.area_ratio_range)
            theoretical_side = np.sqrt(total_area / area_ratio)
            side = candidates[np.argmin(np.abs(candidates - theoretical_side))]
            return (side, side)
    
    def _generate_cooling_lines(self, layout_domain: Tuple[float, float]) -> List[Dict[str, Any]]:
        """生成散热线"""
        domain_x, domain_y = layout_domain
        # 支持新的散热线配置
        if hasattr(self.config.cooling, 'min_num') and hasattr(self.config.cooling, 'max_num'):
            num_lines = random.randint(self.config.cooling.min_num, self.config.cooling.max_num)
        else:
            num_lines = random.randint(self.config.cooling.min_lines, self.config.cooling.max_lines)
        
        cooling_lines = []
        attempts = 0
        
        while len(cooling_lines) < num_lines and attempts < self.config.cooling.max_attempts:
            attempts += 1
            
            # 选择边界
            edge = random.choice(self.config.cooling.edges)
            
            # 生成长度
            line_len = random.uniform(*self.config.cooling.length_range)
            
            # 生成端点
            if edge in ["bottom", "top"]:
                if line_len > domain_x:
                    continue
                x_start = random.uniform(0, domain_x - line_len)
                x_end = x_start + line_len
                y_pos = 0.0 if edge == "bottom" else domain_y
                endpoints = [(x_start, y_pos), (x_end, y_pos)]
            else:  # left, right
                if line_len > domain_y:
                    continue
                y_start = random.uniform(0, domain_y - line_len)
                y_end = y_start + line_len
                x_pos = 0.0 if edge == "left" else domain_x
                endpoints = [(x_pos, y_start), (x_pos, y_end)]
            
            # 检查重叠
            new_line = {"edge": edge, "endpoints": endpoints, "length": line_len}
            if not self._check_line_overlap(new_line, cooling_lines):
                cooling_lines.append(new_line)
        
        return cooling_lines
    
    def _check_line_overlap(self, new_line: Dict, existing_lines: List[Dict]) -> bool:
        """检查散热线重叠"""
        if not existing_lines:
            return False
        
        # 简化的重叠检查：检查端点距离
        new_endpoints = new_line["endpoints"]
        for line in existing_lines:
            existing_endpoints = line["endpoints"]
            # 计算最小距离
            min_dist = float('inf')
            for p1 in new_endpoints:
                for p2 in existing_endpoints:
                    dist = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
                    min_dist = min(min_dist, dist)
            
            if min_dist < self.config.cooling.overlap_threshold:
                return True
        
        return False
    
    def _generate_visualizations(self, sample_dir: Path, layout_data: LayoutResult, temp_data: TemperatureResult):
        """生成可视化图像"""
        from simdrivesate.utils.visualization import visualize_field_from_npy
        
        try:
            # 生成布局可视化
            layout_img = sample_dir / "layout.png"
            visualize_layout(
                components=layout_data.components,
                layout_domain=layout_data.layout_domain,
                cooling_lines=layout_data.cooling_lines,
                save_path=str(layout_img)
            )
            
            # 可视化所有npy文件
            for npy_file in sample_dir.glob("*.npy"):
                png_file = npy_file.with_suffix('.png')
                visualize_field_from_npy(
                    str(npy_file), str(png_file), layout_data.layout_domain
                )
        except Exception as e:
            logger.warning(f"可视化生成失败: {str(e)}")
    
    def _get_num_processes(self) -> int:
        """获取并行进程数"""
        if self.config.num_processes is not None:
            return min(self.config.num_processes, self.config.max_processes)
        
        # 自动检测
        cpu_count = multiprocessing.cpu_count()
        return min(cpu_count // 2, self.config.max_processes)
