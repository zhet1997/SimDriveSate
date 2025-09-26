"""
POD温度场预测后端
提供与现有Backend统一的接口，内部调用POD API
"""

import os
import sys
from typing import List, Dict, Tuple, Any
import numpy as np
from pathlib import Path


class PODTemperatureBackend:
    """POD温度场预测后端"""
    
    def __init__(self, model_path: str = None, scaler_path: str = None):
        """
        初始化POD后端
        
        Args:
            model_path: POD模型路径，为None时自动查找
            scaler_path: 标准化器路径，为None时自动查找
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        
        # 如果未指定路径，尝试自动查找
        if self.model_path is None or self.scaler_path is None:
            auto_model, auto_scaler = self._find_model_files()
            self.model_path = self.model_path or auto_model
            self.scaler_path = self.scaler_path or auto_scaler
            
        print(f"[POD后端] 模型路径: {self.model_path}")
        print(f"[POD后端] 标准化器路径: {self.scaler_path}")
    
    def compute(self, json_components: List[Dict[str, Any]], 
                grid_shape: Tuple[int, int], 
                layout_domain: Tuple[float, float] = (0.2, 0.2),
                **kwargs) -> np.ndarray:
        """
        统一计算接口 - 与其他Backend保持一致
        
        Args:
            json_components: UI标准JSON格式组件数据
            grid_shape: 网格形状 (height, width)
            layout_domain: 布局域尺寸 (width, height) 单位：米
            
        Returns:
            np.ndarray: 预测温度场数据数组 (256, 256)
        """
        try:
            # 1. 验证模型文件
            if not self._validate_model_files():
                raise FileNotFoundError("POD模型文件未找到")
            
            # 2. 格式转换
            pod_components = self._convert_ui_to_pod_format(json_components, layout_domain)
            print(f"[POD后端] 转换完成: {len(pod_components)} 个组件")
            
            # 3. 调用POD API
            sys.path.append(str(Path(__file__).parent.parent.parent / "pod_simple"))
            from api_interface import predict_temperature_from_json
            
            temperature_fields = predict_temperature_from_json(
                [pod_components],  # 包装为样本列表
                self.model_path,
                self.scaler_path
            )
            
            # 4. 返回第一个样本的结果
            result = temperature_fields[0]  # (256, 256)
            print(f"[POD后端] 预测完成: {result.shape}, 温度范围: [{result.min():.1f}, {result.max():.1f}]K")
            
            return result
            
        except Exception as e:
            print(f"[POD后端] 预测失败: {e}")
            # 返回零数组以避免UI崩溃
            return np.zeros(grid_shape, dtype=np.float32)
    
    def _convert_ui_to_pod_format(self, json_components: List[Dict], 
                                 layout_domain: Tuple[float, float]) -> List[Dict]:
        """
        格式转换：UI JSON -> POD API格式
        
        关键转换：
        1. 坐标系：米 -> [0, 255]像素
        2. 添加node_position字段
        3. 移除UI特有字段（如id）
        """
        pod_components = []
        
        for comp in json_components:
            # 坐标转换：米 -> [0, 255]像素
            center_meters = comp['center']  # [x_meters, y_meters]
            
            # 转换到[0, 255]像素坐标系
            pixel_x = int(center_meters[0] / layout_domain[0] * 255)
            pixel_y = int(center_meters[1] / layout_domain[1] * 255)
            
            # 边界检查
            pixel_x = max(0, min(255, pixel_x))
            pixel_y = max(0, min(255, pixel_y))
            
            # 构建POD格式组件
            pod_comp = {
                'shape': comp['shape'],
                'power': comp['power'],
                'center': [pixel_x, pixel_y],  # POD API的center使用像素坐标
                'node_position': [pixel_x, pixel_y],  # 网格特征必需字段
            }
            
            # 添加尺寸信息
            if comp['shape'] == 'rect':
                pod_comp['width'] = comp.get('width', 0.01)
                pod_comp['height'] = comp.get('height', 0.01)
            elif comp['shape'] == 'circle':
                pod_comp['radius'] = comp.get('radius', 0.01)
            elif comp['shape'] == 'capsule':
                pod_comp['length'] = comp.get('length', 0.02)
                pod_comp['width'] = comp.get('width', 0.01)
            
            pod_components.append(pod_comp)
        
        return pod_components
    
    def _find_model_files(self) -> Tuple[str, str]:
        """自动查找POD模型文件"""
        # 查找results目录下的模型文件
        project_root = Path(__file__).parent.parent.parent
        results_dir = project_root / "results"
        
        if not results_dir.exists():
            print("[POD后端] results目录不存在")
            return None, None
        
        # 查找最新的run目录
        run_dirs = sorted(results_dir.glob("run_*"), reverse=True)
        
        for run_dir in run_dirs:
            model_file = run_dir / "pod_model.pkl"
            scaler_file = run_dir / "scaler.pkl"
            
            if model_file.exists() and scaler_file.exists():
                print(f"[POD后端] 找到模型文件: {run_dir}")
                return str(model_file), str(scaler_file)
        
        print("[POD后端] 未找到可用的模型文件")
        return None, None
    
    def _validate_model_files(self) -> bool:
        """验证模型文件是否存在"""
        if not self.model_path or not Path(self.model_path).exists():
            print(f"[POD后端] 模型文件不存在: {self.model_path}")
            return False
        
        if self.scaler_path and not Path(self.scaler_path).exists():
            print(f"[POD后端] 标准化器文件不存在: {self.scaler_path}")
            # scaler_path可选，不阻止执行
        
        return True