"""
SDF (有符号距离场) 计算服务
从sdf_backend.py迁移的核心计算逻辑
"""

import numpy as np
import math
import time
from typing import List, Dict, Tuple, Any
from .base_service import ComputationService


class SDFService(ComputationService):
    """SDF计算服务 - 计算场景的有向距离函数"""
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain=(0.2, 0.2),
                **kwargs) -> Dict[str, Any]:
        """
        计算场景的有向距离函数(SDF)
        
        Args:
            json_components: JSON格式组件数据
            grid_shape: 网格形状 (height, width)
            layout_domain: 布局域尺寸 (width, height) 单位：米
            
        Returns:
            包含SDF数据和元数据的字典
        """
        start_time = time.time()
        
        try:
            # 验证输入
            is_valid, error_msg = self.validate_input(json_components, grid_shape)
            if not is_valid:
                return {
                    "data": None,
                    "metadata": {},
                    "computation_time": time.time() - start_time,
                    "success": False,
                    "error": error_msg
                }
            
            print(f"[SDFService] 使用布局域: {layout_domain}米, 网格: {grid_shape}, 组件数: {len(json_components)}")
            
            # 调试组件坐标范围
            if json_components:
                centers = [comp.get('center', [0, 0]) for comp in json_components]
                x_coords = [c[0] for c in centers]
                y_coords = [c[1] for c in centers]
                print(f"[SDFService] 组件坐标范围: X=[{min(x_coords):.4f}, {max(x_coords):.4f}], Y=[{min(y_coords):.4f}, {max(y_coords):.4f}]")
            
            height, width = grid_shape
            sdf = np.full((height, width), float('inf'))
            
            # 计算每个像素的有向距离
            for y_idx in range(height):
                for x_idx in range(width):
                    # 转换像素坐标到实际坐标
                    x = (x_idx + 0.5) * (layout_domain[0] / width)
                    y = (y_idx + 0.5) * (layout_domain[1] / height)
                    
                    # 计算到所有元件的最小距离
                    min_dist = float('inf')
                    for comp in json_components:
                        dist = self._distance_to_component((x, y), comp)
                        if dist < min_dist:
                            min_dist = dist
                    
                    sdf[y_idx, x_idx] = min_dist
            
            computation_time = time.time() - start_time
            
            return {
                "data": sdf,
                "metadata": {
                    "computation_type": "SDF",
                    "grid_shape": grid_shape,
                    "layout_domain": layout_domain,
                    "component_count": len(json_components),
                    "units": "meters"
                },
                "computation_time": computation_time,
                "success": True,
                "error": None
            }
            
        except Exception as e:
            return {
                "data": None,
                "metadata": {},
                "computation_time": time.time() - start_time,
                "success": False,
                "error": f"SDF计算失败: {str(e)}"
            }
    
    def _distance_to_component(self, point: Tuple[float, float], component: Dict[str, Any]) -> float:
        """计算点到组件的有向距离"""
        x, y = point
        center = component.get('center', [0, 0])
        # Physical格式严格使用type字段
        shape = component.get('type', 'unknown')
        
        # 散热器和传感器不参与SDF计算
        if shape in ['radiator', 'sensor']:
            return float('inf')
        
        # 计算不同形状的距离
        if shape == 'rect':
            width = component.get('width', 0.01)
            height = component.get('height', 0.01)
            return self._distance_to_rect((x, y), center, (width, height))
        elif shape == 'circle':
            radius = component.get('radius', 0.005)
            return self._distance_to_circle((x, y), center, radius)
        elif shape == 'capsule':
            length = component.get('length', 0.02)
            width = component.get('width', 0.01)
            return self._distance_to_capsule((x, y), center, (length, width))
        
        return float('inf')
    
    def _distance_to_rect(self, point: Tuple[float, float], center: Tuple[float, float], 
                          size: Tuple[float, float]) -> float:
        """计算点到矩形的有向距离"""
        px, py = point
        cx, cy = center
        w, h = size
        
        # 计算到矩形边界的距离
        dx = max(px - (cx + w/2), (cx - w/2) - px, 0)
        dy = max(py - (cy + h/2), (cy - h/2) - py, 0)
        
        # 检查点是否在矩形内部
        inside = (px >= cx - w/2 and px <= cx + w/2 and 
                  py >= cy - h/2 and py <= cy + h/2)
        
        distance = math.sqrt(dx*dx + dy*dy)
        return -distance if inside else distance
    
    def _distance_to_circle(self, point: Tuple[float, float], center: Tuple[float, float], 
                            radius: float) -> float:
        """计算点到圆形的有向距离"""
        dx = point[0] - center[0]
        dy = point[1] - center[1]
        distance = math.sqrt(dx*dx + dy*dy)
        return distance - radius
    
    def _distance_to_capsule(self, point: Tuple[float, float], center: Tuple[float, float], 
                            size: Tuple[float, float]) -> float:
        """计算点到胶囊形的有向距离"""
        px, py = point
        cx, cy = center
        length, width = size
        
        # 胶囊形可以看作是矩形两端加上半圆
        # 简化实现：当作矩形处理
        return self._distance_to_rect(point, center, size)
