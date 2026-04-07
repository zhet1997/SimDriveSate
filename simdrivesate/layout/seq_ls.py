"""
SeqLS 序列布局算法

支持三种形状的元件布局：
- 矩形（rect）
- 圆形（circle）
- 胶囊（capsule，支持0°和90°旋转）

该模块实现了基于VEM（Virtual Element Matrix）的序列布局算法，
通过在网格上进行碰撞检测和可行性分析，实现元件的无重叠布局。
"""

import numpy as np
import random
from typing import List, Tuple, Dict, Optional
from .interfaces import LayoutInterface, LayoutConfig, LayoutResult, ComponentSpec


class SeqLS(LayoutInterface):
    """序列布局算法实现类"""
    
    def __init__(self, config: LayoutConfig):
        """
        初始化SeqLS布局算法
        
        Args:
            config: 布局配置对象
        """
        super().__init__(config)
        
        self.layout_width, self.layout_height = config.layout_domain
        self.mesh_N, self.mesh_M = config.mesh_size
        self.total_nodes = (self.mesh_N + 1, self.mesh_M + 1)
        self.tolerance = config.tolerance
        self.max_attempts = config.max_sampling_attempts
        
        # 网格单元尺寸（物理单位）
        self.grid_width = self.layout_width / self.mesh_M
        self.grid_height = self.layout_height / self.mesh_N
        
        # 初始化布局容器 VEM（全0矩阵）
        self.VEM0 = np.zeros(self.total_nodes, dtype=int)
        
        # 存储已放置元件的VEM矩阵
        self.placed_vems = []
    
    def layout(self, components: List[Dict]) -> LayoutResult:
        """
        执行布局算法
        
        Args:
            components: 元件列表，每个元件是字典
        
        Returns:
            LayoutResult: 布局结果对象
        """
        try:
            # 验证元件
            if not self.validate_components(components):
                return LayoutResult(
                    success=False,
                    components=[],
                    layout_domain=self.config.layout_domain,
                    mesh_size=self.config.mesh_size,
                    message="元件验证失败"
                )
            
            # 执行布局采样
            placed_components = self._layout_sampling(components)
            
            # 转换为ComponentSpec对象
            component_specs = []
            for comp in placed_components:
                spec = ComponentSpec(
                    id=comp['id'],
                    shape=comp['shape'],
                    power=comp.get('power', 0.0),
                    total_power=comp.get('total_power', 0.0),
                    area=comp.get('area', 0.0),
                    center=comp.get('center'),
                    width=comp.get('width'),
                    height=comp.get('height'),
                    radius=comp.get('radius'),
                    length=comp.get('length'),
                    rotation=comp.get('rotation')
                )
                component_specs.append(spec)
            
            # 是否全部元件都成功放置
            all_placed = len(placed_components) == len(components)
            
            # 根据配置决定是否接受部分布局
            if self.config.require_all_components:
                # 要求所有元件都必须布局成功
                layout_success = all_placed
                message = "布局成功" if all_placed else f"布局失败：{len(placed_components)}/{len(components)} 元件未全部放置"
            else:
                # 允许部分布局，只要有元件成功放置就视为成功
                layout_success = len(placed_components) > 0
                if all_placed:
                    message = "布局成功：所有元件已放置"
                else:
                    message = f"部分布局成功：{len(placed_components)}/{len(components)} 元件已放置"
            
            return LayoutResult(
                success=layout_success,
                all_placed=all_placed,
                components=component_specs,
                layout_domain=self.config.layout_domain,
                mesh_size=self.config.mesh_size,
                message=message
            )
            
        except Exception as e:
            return LayoutResult(
                success=False,
                components=[],
                layout_domain=self.config.layout_domain,
                mesh_size=self.config.mesh_size,
                message=f"布局异常：{str(e)}"
            )
    
    def validate_components(self, components: List[Dict]) -> bool:
        """
        验证元件规格是否合法
        
        Args:
            components: 元件列表
        
        Returns:
            bool: 验证是否通过
        """
        try:
            self._check_component_size_vs_grid(components)
            return True
        except ValueError as e:
            print(f"元件验证失败：{str(e)}")
            return False
    
    def _layout_sampling(self, components: List[Dict]) -> List[Dict]:
        """
        执行布局采样（内部方法）
        
        Args:
            components: 元件列表
        
        Returns:
            List[Dict]: 已放置的元件列表（包含center坐标）
        """
        # 重置状态
        self.VEM0 = np.zeros(self.total_nodes, dtype=int)
        self.placed_vems = []
        
        # 按面积降序排序（大元件优先）
        components_sorted = sorted(
            components,
            key=self._calculate_component_area,
            reverse=True
        )
        
        placed_components = []
        
        for component in components_sorted:
            # 识别可行区域
            feasible_region = self._identify_feasible_region(
                component, self.placed_vems
            )
            
            # 随机采样位置
            sampled_node = self._sample_feasible_position(
                component, feasible_region, self.max_attempts
            )
            
            if sampled_node is None:
                print(f"警告：无法为元件 ID {component['id']} 找到合适位置")
                continue
            
            # 计算物理坐标
            physical_center = self._node_to_physical(*sampled_node)
            
            # 添加中心坐标
            component_with_center = component.copy()
            component_with_center["center"] = physical_center
            
            # 离散化元件并保存VEM
            component_vem = self._discretize_component(component, physical_center)
            self.placed_vems.append(component_vem)
            placed_components.append(component_with_center)
            
            # 更新全局VEM
            self.VEM0 = np.logical_or(self.VEM0, component_vem).astype(int)
        
        return placed_components
    
    def _check_component_size_vs_grid(self, components: List[Dict]):
        """
        校验元件尺寸是否小于网格单元尺寸
        
        Args:
            components: 元件列表
        
        Raises:
            ValueError: 元件尺寸不满足要求
        """
        for comp in components:
            comp_id = comp["id"]
            shape = comp["shape"]
            errors = []
            
            if shape == "rect":
                w = comp["width"]
                h = comp["height"]
                if w < self.grid_width:
                    errors.append(f"宽度 {w}m 小于网格宽度 {self.grid_width:.4f}m")
                if h < self.grid_height:
                    errors.append(f"高度 {h}m 小于网格高度 {self.grid_height:.4f}m")
            
            elif shape == "circle":
                diameter = 2 * comp["radius"]
                if diameter < self.grid_width:
                    errors.append(f"直径 {diameter}m 小于网格宽度 {self.grid_width:.4f}m")
                if diameter < self.grid_height:
                    errors.append(f"直径 {diameter}m 小于网格高度 {self.grid_height:.4f}m")
            
            elif shape == "capsule":
                width = comp["width"]
                rotation = comp.get("rotation", 0)
                if rotation == 0:
                    if width < self.grid_height:
                        errors.append(f"宽度 {width}m 小于网格高度 {self.grid_height:.4f}m")
                else:
                    if width < self.grid_width:
                        errors.append(f"宽度 {width}m 小于网格宽度 {self.grid_width:.4f}m")
            
            if errors:
                error_msg = (
                    f"元件 ID {comp_id}（形状：{shape}）存在尺寸问题：\n"
                    f"  - {'; '.join(errors)}\n"
                    "  建议：减小网格尺寸/增大元件尺寸/调整网格数量。"
                )
                raise ValueError(error_msg)
    
    def _calculate_component_area(self, component: Dict) -> float:
        """
        计算元件面积
        
        Args:
            component: 元件字典
        
        Returns:
            float: 面积值
        """
        shape = component["shape"]
        
        if shape == "rect":
            return component["width"] * component["height"]
        elif shape == "circle":
            return np.pi * component["radius"] ** 2
        elif shape == "capsule":
            radius = component["width"] / 2
            rect_area = (component["length"] - component["width"]) * component["width"]
            circle_area = np.pi * radius ** 2
            return rect_area + circle_area
        
        return 0.0
    
    def _discretize_component(
        self, component: Dict, center: Tuple[float, float]
    ) -> np.ndarray:
        """
        将元件离散化为VEM矩阵
        
        Args:
            component: 元件字典
            center: 中心坐标 (x, y)
        
        Returns:
            np.ndarray: VEM矩阵
        """
        vem = np.zeros(self.total_nodes, dtype=int)
        center_x, center_y = center
        shape = component["shape"]
        
        if shape == "rect":
            vem = self._discretize_rect(vem, component, center_x, center_y)
        elif shape == "circle":
            vem = self._discretize_circle(vem, component, center_x, center_y)
        elif shape == "capsule":
            vem = self._discretize_capsule(vem, component, center_x, center_y)
        
        return vem
    
    def _discretize_rect(
        self, vem: np.ndarray, component: Dict, cx: float, cy: float
    ) -> np.ndarray:
        """离散化矩形"""
        w, h = component["width"], component["height"]
        half_w, half_h = w / 2, h / 2
        
        min_x = cx - half_w + self.tolerance
        max_x = cx + half_w - self.tolerance
        min_y = cy - half_h + self.tolerance
        max_y = cy + half_h - self.tolerance
        
        start_row = max(0, int(np.floor(min_y / self.grid_height)))
        end_row = min(self.mesh_N, int(np.ceil(max_y / self.grid_height)))
        start_col = max(0, int(np.floor(min_x / self.grid_width)))
        end_col = min(self.mesh_M, int(np.ceil(max_x / self.grid_width)))
        
        for row in range(start_row, end_row + 1):
            for col in range(start_col, end_col + 1):
                vem[row][col] = 1
        
        return vem
    
    def _discretize_circle(
        self, vem: np.ndarray, component: Dict, cx: float, cy: float
    ) -> np.ndarray:
        """离散化圆形"""
        r = component["radius"]
        
        min_x = cx - r + self.tolerance
        max_x = cx + r - self.tolerance
        min_y = cy - r + self.tolerance
        max_y = cy + r - self.tolerance
        
        start_row = max(0, int(np.floor(min_y / self.grid_height)))
        end_row = min(self.mesh_N, int(np.ceil(max_y / self.grid_height)))
        start_col = max(0, int(np.floor(min_x / self.grid_width)))
        end_col = min(self.mesh_M, int(np.ceil(max_x / self.grid_width)))
        
        for row in range(start_row, end_row + 1):
            for col in range(start_col, end_col + 1):
                node_corners = [
                    (col * self.grid_width, row * self.grid_height),
                    ((col + 1) * self.grid_width, row * self.grid_height),
                    (col * self.grid_width, (row + 1) * self.grid_height),
                    ((col + 1) * self.grid_width, (row + 1) * self.grid_height)
                ]
                
                # 检查任一角点是否在圆内
                corner_in_circle = False
                for (x, y) in node_corners:
                    corner_dist_sq = (x - cx) ** 2 + (y - cy) ** 2
                    if corner_dist_sq <= (r ** 2) + self.tolerance:
                        corner_in_circle = True
                        break
                
                if corner_in_circle:
                    # 标记相邻节点
                    neighbor_offsets = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    for dr, dc in neighbor_offsets:
                        nr = np.clip(row + dr, 0, self.mesh_N)
                        nc = np.clip(col + dc, 0, self.mesh_M)
                        vem[nr][nc] = 1
        
        return vem
    
    def _discretize_capsule(
        self, vem: np.ndarray, component: Dict, cx: float, cy: float
    ) -> np.ndarray:
        """离散化胶囊（支持旋转）"""
        length = component["length"]
        width = component["width"]
        rotation = component.get("rotation", 0)
        radius = width / 2
        rect_length = length - width
        
        if rotation == 0:
            # 横向：长轴沿X轴
            vem = self._discretize_capsule_horizontal(
                vem, cx, cy, rect_length, radius
            )
        else:
            # 纵向：长轴沿Y轴
            vem = self._discretize_capsule_vertical(
                vem, cx, cy, rect_length, radius
            )
        
        return vem
    
    def _discretize_capsule_horizontal(
        self, vem: np.ndarray, cx: float, cy: float,
        rect_length: float, radius: float
    ) -> np.ndarray:
        """离散化横向胶囊"""
        # 中间矩形
        rect_min_x = cx - rect_length / 2 + self.tolerance
        rect_max_x = cx + rect_length / 2 - self.tolerance
        rect_min_y = cy - radius + self.tolerance
        rect_max_y = cy + radius - self.tolerance
        
        start_row = max(0, int(np.floor(rect_min_y / self.grid_height)))
        end_row = min(self.mesh_N, int(np.ceil(rect_max_y / self.grid_height)))
        start_col = max(0, int(np.floor(rect_min_x / self.grid_width)))
        end_col = min(self.mesh_M, int(np.ceil(rect_max_x / self.grid_width)))
        
        for row in range(start_row, end_row + 1):
            for col in range(start_col, end_col + 1):
                vem[row][col] = 1
        
        # 左端半圆
        left_cx = rect_min_x
        vem = self._discretize_semicircle(vem, left_cx, cy, radius)
        
        # 右端半圆
        right_cx = rect_max_x
        vem = self._discretize_semicircle(vem, right_cx, cy, radius)
        
        return vem
    
    def _discretize_capsule_vertical(
        self, vem: np.ndarray, cx: float, cy: float,
        rect_length: float, radius: float
    ) -> np.ndarray:
        """离散化纵向胶囊"""
        # 中间矩形
        rect_min_y = cy - rect_length / 2 + self.tolerance
        rect_max_y = cy + rect_length / 2 - self.tolerance
        rect_min_x = cx - radius + self.tolerance
        rect_max_x = cx + radius - self.tolerance
        
        start_row = max(0, int(np.floor(rect_min_y / self.grid_height)))
        end_row = min(self.mesh_N, int(np.ceil(rect_max_y / self.grid_height)))
        start_col = max(0, int(np.floor(rect_min_x / self.grid_width)))
        end_col = min(self.mesh_M, int(np.ceil(rect_max_x / self.grid_width)))
        
        for row in range(start_row, end_row + 1):
            for col in range(start_col, end_col + 1):
                vem[row][col] = 1
        
        # 下端半圆
        bottom_cy = rect_min_y
        vem = self._discretize_semicircle(vem, cx, bottom_cy, radius)
        
        # 上端半圆
        top_cy = rect_max_y
        vem = self._discretize_semicircle(vem, cx, top_cy, radius)
        
        return vem
    
    def _discretize_semicircle(
        self, vem: np.ndarray, cx: float, cy: float, radius: float
    ) -> np.ndarray:
        """离散化半圆"""
        min_x = cx - radius + self.tolerance
        max_x = cx + radius - self.tolerance
        min_y = cy - radius + self.tolerance
        max_y = cy + radius - self.tolerance
        
        start_row = max(0, int(np.floor(min_y / self.grid_height)))
        end_row = min(self.mesh_N, int(np.ceil(max_y / self.grid_height)))
        start_col = max(0, int(np.floor(min_x / self.grid_width)))
        end_col = min(self.mesh_M, int(np.ceil(max_x / self.grid_width)))
        
        neighbor_offsets = [(0, 0), (0, 1), (1, 0), (1, 1)]
        
        for row in range(start_row, end_row + 1):
            for col in range(start_col, end_col + 1):
                node_corners = [
                    (col * self.grid_width, row * self.grid_height),
                    ((col + 1) * self.grid_width, row * self.grid_height),
                    (col * self.grid_width, (row + 1) * self.grid_height),
                    ((col + 1) * self.grid_width, (row + 1) * self.grid_height)
                ]
                
                has_corner_in_circle = False
                for (x, y) in node_corners:
                    dist_sq = (x - cx) ** 2 + (y - cy) ** 2
                    if dist_sq <= (radius ** 2) + self.tolerance:
                        has_corner_in_circle = True
                        break
                
                if has_corner_in_circle:
                    for dr, dc in neighbor_offsets:
                        nr = np.clip(row + dr, 0, self.mesh_N)
                        nc = np.clip(col + dc, 0, self.mesh_M)
                        vem[nr][nc] = 1
        
        return vem
    
    def _identify_feasible_region(
        self, component: Dict, placed_vems: List[np.ndarray]
    ) -> np.ndarray:
        """
        识别可行布局区域
        
        Args:
            component: 元件字典
            placed_vems: 已放置元件的VEM列表
        
        Returns:
            np.ndarray: 可行区域矩阵（0=可行，1=不可行）
        """
        integrated_evem = np.zeros(self.total_nodes, dtype=int)
        shape = component["shape"]
        
        # 1. 计算边界约束
        if shape == "rect":
            w, h = component["width"], component["height"]
            min_valid_x = w / 2
            max_valid_x = self.layout_width - w / 2
            min_valid_y = h / 2
            max_valid_y = self.layout_height - h / 2
        
        elif shape == "circle":
            r = component["radius"]
            min_valid_x = r
            max_valid_x = self.layout_width - r
            min_valid_y = r
            max_valid_y = self.layout_height - r
        
        elif shape == "capsule":
            length, width = component["length"], component["width"]
            rotation = component.get("rotation", 0)
            
            if rotation == 0:
                min_valid_x = length / 2
                max_valid_x = self.layout_width - length / 2
                min_valid_y = width / 2
                max_valid_y = self.layout_height - width / 2
            else:
                min_valid_x = width / 2
                max_valid_x = self.layout_width - width / 2
                min_valid_y = length / 2
                max_valid_y = self.layout_height - length / 2
        
        # 2. 标记超出边界的位置
        for row in range(self.total_nodes[0]):
            for col in range(self.total_nodes[1]):
                x, y = self._node_to_physical(row, col)
                if (x < min_valid_x or x > max_valid_x or
                    y < min_valid_y or y > max_valid_y):
                    integrated_evem[row][col] = 1
        
        # 3. 叠加已放置元件的约束
        for placed_vem in placed_vems:
            integrated_evem = np.logical_or(
                integrated_evem, placed_vem
            ).astype(int)
        
        return integrated_evem
    
    def _sample_feasible_position(
        self, component: Dict, feasible_region: np.ndarray,
        max_attempts: int
    ) -> Optional[Tuple[int, int]]:
        """
        在可行区域中随机采样位置
        
        Args:
            component: 元件字典
            feasible_region: 可行区域矩阵
            max_attempts: 最大尝试次数
        
        Returns:
            Optional[Tuple[int, int]]: 节点坐标(row, col)，失败返回None
        """
        zero_indices = np.argwhere(feasible_region == 0)
        if not zero_indices.size:
            return None
        
        for _ in range(max_attempts):
            sampled_node = tuple(
                zero_indices[random.randint(0, len(zero_indices) - 1)]
            )
            row, col = sampled_node
            
            # 生成临时VEM检查碰撞
            physical_center = self._node_to_physical(row, col)
            temp_vem = self._discretize_component(component, physical_center)
            
            # 检查是否与已放置元件重叠
            overlap = False
            for placed_vem in self.placed_vems:
                if np.any(np.logical_and(temp_vem, placed_vem)):
                    overlap = True
                    break
            
            if not overlap:
                return sampled_node
        
        return None
    
    def _node_to_physical(self, node_row: int, node_col: int) -> Tuple[float, float]:
        """
        网格节点坐标转物理坐标
        
        Args:
            node_row: 节点行索引
            node_col: 节点列索引
        
        Returns:
            Tuple[float, float]: 物理坐标 (x, y)
        """
        return (
            node_col * self.grid_width,
            node_row * self.grid_height
        )

