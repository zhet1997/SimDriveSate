"""
轻量化JSON处理器
处理UI格式与JSON格式之间的转换和文件I/O操作
"""

import json
import os
from typing import List, Dict, Any, Optional


class JSONProcessor:
    """轻量化JSON处理器"""
    
    # 场景缩放系数：1米 = 1000像素
    SCENE_SCALE = 1000.0
    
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
        
        # 转换为UI格式
        return JSONProcessor.json_to_ui_format(json_components)
    
    @staticmethod
    def save_to_file(ui_components: List[Dict[str, Any]], file_path: str) -> None:
        """将UI格式组件数据保存为JSON文件
        
        Args:
            ui_components: UI格式的组件列表
            file_path: 保存路径
        """
        # 转换为JSON格式
        json_components = JSONProcessor.ui_to_json_format(ui_components)
        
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
    def json_to_ui_format(json_components: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """将JSON格式转换为UI格式
        
        JSON格式 -> UI格式
        """
        ui_components = []
        
        for comp in json_components:
            ui_comp = {
                "id": str(comp.get("id", 0)),  # 转换为字符串ID
                "type": comp["shape"],  # shape -> type
                "power": comp.get("power", 0)
            }
            
            # 坐标转换：米 -> 像素
            center_m = comp["center"]
            ui_comp["coords"] = [
                center_m[0] * JSONProcessor.SCENE_SCALE,
                center_m[1] * JSONProcessor.SCENE_SCALE
            ]
            
            # 尺寸转换：米 -> 像素
            if comp["shape"] == "rect":
                ui_comp["size"] = [
                    comp["width"] * JSONProcessor.SCENE_SCALE,
                    comp["height"] * JSONProcessor.SCENE_SCALE
                ]
            elif comp["shape"] == "circle":
                radius_pixels = comp["radius"] * JSONProcessor.SCENE_SCALE
                ui_comp["size"] = [radius_pixels * 2, radius_pixels * 2]
                ui_comp["radius"] = radius_pixels
            elif comp["shape"] == "capsule":
                ui_comp["size"] = [
                    comp["length"] * JSONProcessor.SCENE_SCALE,
                    comp["width"] * JSONProcessor.SCENE_SCALE
                ]
            
            ui_components.append(ui_comp)
        
        return ui_components
    
    @staticmethod
    def ui_to_json_format(ui_components: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """将UI格式转换为JSON格式
        
        UI格式 -> JSON格式
        """
        json_components = []
        
        for ui_comp in ui_components:
            # 处理ID转换：字符串ID -> 整数ID
            ui_id = ui_comp.get("id", 0)
            if isinstance(ui_id, str):
                # 从字符串ID中提取数字部分，如果是comp_xxx格式
                if ui_id.startswith("comp_"):
                    try:
                        # 使用hash函数生成一个稳定的整数ID
                        json_id = hash(ui_id) % 1000000  # 限制在合理范围内
                        if json_id < 0:
                            json_id = -json_id  # 确保为正数
                    except:
                        json_id = 0
                else:
                    try:
                        json_id = int(ui_id)
                    except:
                        json_id = 0
            else:
                json_id = int(ui_id)
                
            json_comp = {
                "id": json_id,
                "shape": ui_comp["type"],  # type -> shape
                "power": ui_comp.get("power", 0)
            }
            
            # 坐标转换：像素 -> 米
            coords_pixels = ui_comp["coords"]
            json_comp["center"] = [
                coords_pixels[0] / JSONProcessor.SCENE_SCALE,
                coords_pixels[1] / JSONProcessor.SCENE_SCALE
            ]
            
            # 尺寸转换：像素 -> 米
            size_pixels = ui_comp.get("size", [0, 0])
            if ui_comp["type"] == "rect":
                json_comp["width"] = size_pixels[0] / JSONProcessor.SCENE_SCALE
                json_comp["height"] = size_pixels[1] / JSONProcessor.SCENE_SCALE
            elif ui_comp["type"] == "circle":
                radius_pixels = ui_comp.get("radius", size_pixels[0] / 2)
                json_comp["radius"] = radius_pixels / JSONProcessor.SCENE_SCALE
            elif ui_comp["type"] == "capsule":
                json_comp["length"] = size_pixels[0] / JSONProcessor.SCENE_SCALE
                json_comp["width"] = size_pixels[1] / JSONProcessor.SCENE_SCALE
            
            json_components.append(json_comp)
        
        return json_components


# 简化的函数接口
def load_components_from_json(file_path: str) -> List[Dict[str, Any]]:
    """加载JSON文件并返回UI格式组件"""
    return JSONProcessor.load_from_file(file_path)


def save_components_to_json(ui_components: List[Dict[str, Any]], file_path: str) -> None:
    """保存UI格式组件为JSON文件"""
    JSONProcessor.save_to_file(ui_components, file_path)
