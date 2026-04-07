from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Any, Optional
import json

@dataclass
class SampleDefinition:
    """
    标准样本定义格式
    
    这是项目内部的标准中间格式，完整定义一个样本（布局+求解器参数）。
    仅凭此文件即可重新运行所有计算流程。
    
    Attributes:
        sample_id: 样本ID
        version: 格式版本号
        created_at: 创建时间（ISO 8601格式）
        layout_domain: 布局域尺寸 (width, height)
        components: 元件列表
        cooling_lines: 散热线列表
        solver_config: 求解器配置
        units: 单位信息
    """
    sample_id: int
    layout_domain: Tuple[float, float]
    components: List[Dict[str, Any]]
    cooling_lines: List[Dict[str, Any]]
    solver_config: Dict[str, Any]
    version: str = "1.0"
    created_at: Optional[str] = None
    units: Dict[str, str] = field(default_factory=lambda: {
        "length": "m",
        "temperature": "K",
        "power": "W",
        "thermal_conductivity": "W/(m·K)"
    })
    
    def __post_init__(self):
        """初始化后处理"""
        # 自动生成创建时间
        if self.created_at is None:
            from datetime import datetime
            self.created_at = datetime.now().isoformat()
        
        # 确保 layout_domain 是 tuple
        if isinstance(self.layout_domain, list):
            self.layout_domain = tuple(self.layout_domain)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "version": self.version,
            "sample_id": self.sample_id,
            "created_at": self.created_at,
            "layout_domain": {
                "width": self.layout_domain[0],
                "height": self.layout_domain[1]
            },
            "components": self.components,
            "cooling_lines": self.cooling_lines,
            "solver_config": self.solver_config,
            "units": self.units
        }
    
    def to_json(self, filepath: str):
        """保存为JSON文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SampleDefinition':
        """从字典创建"""
        # 处理 layout_domain
        if isinstance(data.get('layout_domain'), dict):
            layout_domain = (
                data['layout_domain']['width'],
                data['layout_domain']['height']
            )
        else:
            layout_domain = tuple(data['layout_domain'])
        
        return cls(
            version=data.get('version', '1.0'),
            sample_id=data['sample_id'],
            created_at=data.get('created_at'),
            layout_domain=layout_domain,
            components=data['components'],
            cooling_lines=data['cooling_lines'],
            solver_config=data['solver_config'],
            units=data.get('units', {
                "length": "m",
                "temperature": "K",
                "power": "W",
                "thermal_conductivity": "W/(m·K)"
            })
        )
    
    @classmethod
    def from_json(cls, filepath: str) -> 'SampleDefinition':
        """从JSON文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def validate(self) -> Tuple[bool, str]:
        """
        验证数据完整性和有效性
        
        Returns:
            Tuple[bool, str]: (是否有效, 错误信息)
        """
        try:
            # 验证基本字段
            if not isinstance(self.sample_id, int):
                return False, "sample_id must be an integer"
            
            if self.sample_id < 0:
                return False, "sample_id must be non-negative"
            
            # 验证布局域
            if not isinstance(self.layout_domain, (tuple, list)) or len(self.layout_domain) != 2:
                return False, "layout_domain must be a tuple/list of 2 elements (width, height)"
            
            if self.layout_domain[0] <= 0 or self.layout_domain[1] <= 0:
                return False, "layout_domain dimensions must be positive"
            
            # 验证元件列表
            if not isinstance(self.components, list):
                return False, "components must be a list"
            
            for i, comp in enumerate(self.components):
                if not isinstance(comp, dict):
                    return False, f"Component {i} must be a dictionary"
                
                required_fields = ['id', 'shape', 'center', 'power']
                for field in required_fields:
                    if field not in comp:
                        return False, f"Component {i} missing required field: {field}"
                
                # 验证形状特定字段
                if comp['shape'] == 'rect':
                    if 'width' not in comp or 'height' not in comp:
                        return False, f"Rect component {i} missing width or height"
                elif comp['shape'] == 'circle':
                    if 'radius' not in comp:
                        return False, f"Circle component {i} missing radius"
                elif comp['shape'] == 'capsule':
                    if 'length' not in comp or 'width' not in comp:
                        return False, f"Capsule component {i} missing length or width"
            
            # 验证散热线列表
            if not isinstance(self.cooling_lines, list):
                return False, "cooling_lines must be a list"
            
            for i, line in enumerate(self.cooling_lines):
                if not isinstance(line, dict):
                    return False, f"Cooling line {i} must be a dictionary"
                
                required_fields = ['endpoints', 'temperature']
                for field in required_fields:
                    if field not in line:
                        return False, f"Cooling line {i} missing required field: {field}"
            
            # 验证求解器配置
            if not isinstance(self.solver_config, dict):
                return False, "solver_config must be a dictionary"
            
            required_solver_fields = [
                'mesh_size', 'boundary_temperature', 
                'thermal_conductivity', 'numerical_tolerance'
            ]
            for field in required_solver_fields:
                if field not in self.solver_config:
                    return False, f"solver_config missing required field: {field}"
            
            # 验证mesh_size
            mesh_size = self.solver_config['mesh_size']
            if not isinstance(mesh_size, (list, tuple)) or len(mesh_size) != 2:
                return False, "mesh_size must be a list/tuple of 2 integers"
            
            if mesh_size[0] <= 0 or mesh_size[1] <= 0:
                return False, "mesh_size dimensions must be positive"
            
            # 验证温度和导热系数
            if self.solver_config['boundary_temperature'] <= 0:
                return False, "boundary_temperature must be positive"
            
            if self.solver_config['thermal_conductivity'] <= 0:
                return False, "thermal_conductivity must be positive"
            
            return True, "Validation successful"
            
        except Exception as e:
            return False, f"Validation error: {str(e)}"
