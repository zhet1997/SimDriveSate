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

from simdrivesate.layout import SeqLS, LayoutConfig, LayoutResult as LayoutResultBase
from simdrivesate.utils.visualization import visualize_layout

# 延迟导入求解器模块，避免dolfinx依赖问题
try:
    from simdrivesate.solver import TemperatureFieldSolver, SolverConfig as SolverConfigBase, HeatSource, BoundaryCondition
    SOLVER_AVAILABLE = True
except ImportError as e:
    print(f"警告: 求解器模块不可用 ({e})，温度场计算功能将被禁用")
    SOLVER_AVAILABLE = False

from .interfaces import (
    DataGenerationConfig, DataGenerationResult, LayoutResult, TemperatureResult,
    GenerationStage, ComponentConfig, DomainConfig, CoolingConfig, SolverConfig
)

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
        
        # 创建各阶段输出目录
        self.layout_dir = self.output_dir / "layouts"
        self.temperature_dir = self.output_dir / "temperatures"
        self.final_dir = self.output_dir / "samples"
        
        for dir_path in [self.layout_dir, self.temperature_dir, self.final_dir]:
            dir_path.mkdir(exist_ok=True)
        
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
        if not SOLVER_AVAILABLE:
            logger.error("求解器模块不可用，无法计算温度场")
            return []
            
        if GenerationStage.TEMPERATURE not in self.config.enabled_stages:
            logger.warning("温度场计算阶段未启用")
            return []
        
        # 查找已生成的布局文件
        layout_files = list(self.layout_dir.glob("layout_*.json"))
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
        temperature_files = list(self.temperature_dir.glob("temperature_*.json"))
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
            layout_file = self.layout_dir / f"layout_{sample_idx:04d}.json"
            temperature_result = self._generate_single_temperature(layout_file)
            if not temperature_result.success:
                return DataGenerationResult(
                    sample_id=sample_idx,
                    success=False,
                    message=f"温度场计算失败: {temperature_result.message}",
                    layout_result=layout_result
                )
            
            # 阶段3：后处理
            temp_file = self.temperature_dir / f"temperature_{sample_idx:04d}.json"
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
        try:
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
                max_sampling_attempts=self.config.component.max_sampling_attempts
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
                    message="布局生成成功",
                    layout_domain=layout_domain,
                    components=components_dict,
                    cooling_lines=cooling_lines
                )
                
                layout_file = self.layout_dir / f"layout_{sample_idx:04d}.json"
                layout_data.to_json(str(layout_file))
                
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
                
        except Exception as e:
            logger.error(f"布局 {sample_idx} 生成失败: {str(e)}")
            return LayoutResult(
                sample_id=sample_idx,
                success=False,
                message=f"布局生成失败: {str(e)}",
                layout_domain=(0.1, 0.1),
                components=[],
                cooling_lines=[]
            )
    
    def _generate_single_temperature(self, layout_file: Path) -> TemperatureResult:
        """计算单个温度场"""
        if not SOLVER_AVAILABLE:
            return TemperatureResult(
                sample_id=0,
                success=False,
                message="求解器模块不可用",
                boundary_temperature=0.0,
                thermal_conductivity=0.0,
                temperature_field=[],
                heat_source_matrix=[],
                max_temperature=0.0,
                min_temperature=0.0,
                avg_temperature=0.0
            )
            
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
            
            # 生成随机参数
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
                
                temp_file = self.temperature_dir / f"temperature_{layout_data.sample_id:04d}.json"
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
            layout_file = self.layout_dir / f"layout_{temp_data.sample_id:04d}.json"
            if not layout_file.exists():
                return DataGenerationResult(
                    sample_id=temp_data.sample_id,
                    success=False,
                    message="对应的布局文件不存在"
                )
            
            layout_data = LayoutResult.from_json(str(layout_file))
            
            # 创建最终样本目录
            sample_dir = self.final_dir / f"sample_{temp_data.sample_id:04d}"
            sample_dir.mkdir(exist_ok=True)
            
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
            
            # 保存NumPy数组
            np.save(sample_dir / "temperature.npy", np.array(temp_data.temperature_field))
            np.save(sample_dir / "heat_source.npy", np.array(temp_data.heat_source_matrix))
            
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
        if isinstance(self.config.component.num_components_range, tuple):
            min_comp, max_comp = self.config.component.num_components_range
        else:
            min_comp = self.config.component.num_components_range.min
            max_comp = self.config.component.num_components_range.max
        num_components = random.randint(min_comp, max_comp)
        
        components = []
        for i in range(num_components):
            # 选择形状
            shape = random.choices(
                self.config.component.shapes,
                weights=self.config.component.shape_probs
            )[0]
            
            comp = {"id": i, "shape": shape}
            
            # 生成形状参数
            if shape == "rect":
                comp["width"] = round(random.uniform(*self.config.component.rect_width_range), 
                                    self.config.decimal_precision.dimensions)
                comp["height"] = round(random.uniform(*self.config.component.rect_height_range), 
                                     self.config.decimal_precision.dimensions)
            elif shape == "circle":
                comp["radius"] = round(random.uniform(*self.config.component.circle_radius_range), 
                                     self.config.decimal_precision.dimensions)
            elif shape == "capsule":
                comp["length"] = round(random.uniform(*self.config.component.capsule_length_range), 
                                     self.config.decimal_precision.dimensions)
                comp["width"] = round(random.uniform(*self.config.component.capsule_width_range), 
                                    self.config.decimal_precision.dimensions)
                comp["rotation"] = random.choice([0, 90])
            
            # 生成功率（支持复杂功率区间）
            if hasattr(self.config.component, 'power_ranges') and self.config.component.power_ranges:
                # 使用功率区间配置
                power_range = random.choices(
                    self.config.component.power_ranges,
                    weights=[pr.weight for pr in self.config.component.power_ranges]
                )[0]
                power = round(random.uniform(power_range.min, power_range.max), 
                             self.config.decimal_precision.power)
            else:
                # 使用简单功率范围
                power = round(random.uniform(*self.config.component.power_range), 
                             self.config.decimal_precision.power)
            comp["power"] = power
            
            components.append(comp)
        
        return components
    
    def _calculate_layout_domain(self, components: List[Dict[str, Any]]) -> Tuple[float, float]:
        """计算布局域尺寸"""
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
        
        # 选择面积占比
        area_ratio = random.uniform(*self.config.domain.area_ratio_range)
        
        # 计算理论边长
        theoretical_side = np.sqrt(total_area / area_ratio)
        
        # 选择最接近的候选尺寸
        if hasattr(self.config.domain, 'min') and hasattr(self.config.domain, 'max'):
            min_side = self.config.domain.min
            max_side = self.config.domain.max
            step = self.config.domain.step
        else:
            min_side, max_side = self.config.domain.domain_size_range
            step = self.config.domain.domain_step
        
        candidates = np.arange(min_side, max_side + step/2, step)
        diff = np.abs(candidates - theoretical_side)
        matched_side = candidates[np.argmin(diff)]
        
        return (matched_side, matched_side)
    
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
        try:
            # 生成布局可视化
            layout_img = sample_dir / "layout.png"
            visualize_layout(
                components=layout_data.components,
                layout_domain=layout_data.layout_domain,
                save_path=str(layout_img)
            )
            
            # 生成温度场可视化
            temp_img = sample_dir / "temperature.png"
            self._plot_temperature_field(
                temperature_field=temp_data.temperature_field,
                layout_domain=layout_data.layout_domain,
                save_path=str(temp_img)
            )
            
        except Exception as e:
            logger.warning(f"可视化生成失败: {str(e)}")
    
    def _plot_temperature_field(self, temperature_field: List[List[float]], 
                               layout_domain: Tuple[float, float], save_path: str):
        """绘制温度场"""
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(8, 6))
        im = plt.imshow(temperature_field, extent=[0, layout_domain[0], 0, layout_domain[1]], 
                       origin='lower', cmap='hot', aspect='equal')
        plt.colorbar(im, label='温度 (K)')
        plt.title('温度场分布')
        plt.xlabel('X 位置 (m)')
        plt.ylabel('Y 位置 (m)')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _get_num_processes(self) -> int:
        """获取并行进程数"""
        if self.config.num_processes is not None:
            return min(self.config.num_processes, self.config.max_processes)
        
        # 自动检测
        cpu_count = multiprocessing.cpu_count()
        return min(cpu_count // 2, self.config.max_processes)
