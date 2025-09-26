"""
轻量化JSON处理器
处理UI格式与JSON格式之间的转换和文件I/O操作
"""

import json
import os
from typing import List, Dict, Any, Optional


class JSONProcessor:
    """轻量化JSON处理器"""
    
    # 场景缩放系数：1米 = 4000像素（与主程序保持一致）
    SCENE_SCALE = 4000.0
    
    @staticmethod
    def load_from_file(file_path: str) -> List[Dict[str, Any]]:
        """从JSON文件加载组件数据并转换为UI格式
        
        Args:
            file_path: JSON文件路径
            
        Returns:
            UI格式的组件列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON格式错误: {e}")
        
        # 处理不同的JSON格式
        if isinstance(data, list):
            # 直接是组件列表
            json_components = data
        elif isinstance(data, dict) and "components" in data:
            # 包含components字段的格式
            json_components = data["components"]
        else:
            raise ValueError("不支持的JSON格式")
        
        # 转换为物理格式（数据中心格式）
        return JSONProcessor.json_to_physical_format(json_components)
    
    @staticmethod
    def save_to_file(physical_elements: List[Dict[str, Any]], file_path: str) -> None:
        """将物理格式元件数据保存为JSON文件
        
        Args:
            physical_elements: 物理格式的元件列表
            file_path: 保存路径
        """
        # 转换为JSON格式
        json_components = JSONProcessor.physical_to_json_format(physical_elements)
        
        # 确保目录存在
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        
        # 保存文件
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(json_components, f, indent=2, ensure_ascii=False)
        except Exception as e:
            raise IOError(f"保存文件失败: {e}")
    
    @staticmethod
    def json_to_physical_format(json_components: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """将JSON格式转换为物理格式（数据中心格式）
        
        JSON格式 -> 物理格式（保持米单位，用于数据中心存储）
        """
        physical_components = []
        
        for comp in json_components:
            # 处理组件类型字段的不同命名方式
            comp_type = None
            if "shape" in comp:
                comp_type = comp["shape"]
            elif "type" in comp:
                comp_type = comp["type"]
            else:
                raise ValueError(f"组件缺少类型字段(shape/type): {comp}")
            
            # 中心坐标是必需的，不应该有默认值
            if "center" not in comp:
                raise ValueError(f"组件缺少center字段: {comp}")
            
            center_m = comp["center"]
            
            # 物理格式：保持米单位，便于计算和存储
            physical_comp = {
                "id": comp.get("id", 0),  # 保持原始ID类型
                "type": comp_type,  # shape/type -> type
                "power": comp.get("power", 0),
                "center": center_m  # 保持米单位
            }
            
            # 添加尺寸信息：保持米单位
            if comp_type == "rect":
                if "width" not in comp or "height" not in comp:
                    raise ValueError(f"矩形组件缺少width/height字段: {comp}")
                physical_comp["width"] = comp["width"]
                physical_comp["height"] = comp["height"]
            elif comp_type == "circle":
                if "radius" not in comp:
                    raise ValueError(f"圆形组件缺少radius字段: {comp}")
                physical_comp["radius"] = comp["radius"]
            elif comp_type == "capsule":
                if "length" not in comp or "width" not in comp:
                    raise ValueError(f"胶囊组件缺少length/width字段: {comp}")
                physical_comp["length"] = comp["length"]
                physical_comp["width"] = comp["width"]
            elif comp_type == "radiator":
                # 散热器特殊处理：保持米单位
                if "start_point" in comp and "end_point" in comp:
                    physical_comp["start_point"] = comp["start_point"]
                    physical_comp["end_point"] = comp["end_point"]
                else:
                    # 如果没有端点信息，从长度计算
                    length_m = comp.get("length", 0.01)
                    physical_comp["start_point"] = [center_m[0] - length_m/2, center_m[1]]
                    physical_comp["end_point"] = [center_m[0] + length_m/2, center_m[1]]
                    physical_comp["length"] = length_m
                
                physical_comp["cooling_temperature"] = comp.get("cooling_temperature", 273.0)
            
            physical_components.append(physical_comp)
        
        return physical_components
    
    @staticmethod
    def physical_to_json_format(physical_elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """将物理格式转换为JSON格式
        
        物理格式 -> JSON格式（用于文件保存和后端计算）
        """
        json_components = []
        
        for physical_elem in physical_elements:
            # 处理ID转换：字符串ID -> 整数ID
            elem_id = physical_elem.get("id", 0)
            if isinstance(elem_id, str):
                # 从字符串ID中提取数字部分，如果是comp_xxx格式
                if elem_id.startswith("comp_"):
                    try:
                        # 使用hash函数生成一个稳定的整数ID
                        json_id = hash(elem_id) % 1000000  # 限制在合理范围内
                        if json_id < 0:
                            json_id = -json_id  # 确保为正数
                    except:
                        json_id = 0
                else:
                    try:
                        json_id = int(elem_id)
                    except:
                        json_id = 0
            else:
                json_id = int(elem_id)
                
            json_comp = {
                "id": json_id,
                "shape": physical_elem["type"],  # type -> shape (FEniCS接口要求)
                "power": physical_elem.get("power", 0)
            }
            
            # 坐标转换：物理格式已经是米单位，直接使用
            center_meters = physical_elem["center"]
            json_comp["center"] = center_meters
            
            # 尺寸转换：物理格式已经是米单位，直接使用
            if physical_elem["type"] == "rect":
                json_comp["width"] = physical_elem.get("width", 0.01)
                json_comp["height"] = physical_elem.get("height", 0.01)
            elif physical_elem["type"] == "circle":
                json_comp["radius"] = physical_elem.get("radius", 0.005)
            elif physical_elem["type"] == "capsule":
                json_comp["length"] = physical_elem.get("length", 0.02)
                json_comp["width"] = physical_elem.get("width", 0.01)
            elif physical_elem["type"] == "radiator":
                # 散热器特殊处理：边界条件，功率设为0
                json_comp["start_point"] = physical_elem.get("start_point", [0, 0])
                json_comp["end_point"] = physical_elem.get("end_point", [0, 0])
                json_comp["cooling_temperature"] = physical_elem.get("cooling_temperature", 273.0)
                json_comp["power"] = 0  # 散热器是边界条件，不是热源
            
            json_components.append(json_comp)
        
        return json_components


# 简化的函数接口
def load_components_from_json(file_path: str) -> List[Dict[str, Any]]:
    """加载JSON文件并返回物理格式组件（用于数据中心存储）"""
    return JSONProcessor.load_from_file(file_path)


def save_components_to_json(physical_elements: List[Dict[str, Any]], file_path: str) -> None:
    """保存物理格式元件为JSON文件"""
    JSONProcessor.save_to_file(physical_elements, file_path)
