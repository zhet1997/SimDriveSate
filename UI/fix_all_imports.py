#!/usr/bin/env python3
"""
彻底修复所有导入问题
"""

import os
import re
from pathlib import Path

def fix_imports_thoroughly():
    """彻底修复所有导入问题"""
    ui_dir = Path(__file__).parent
    
    # 需要修复的文件和其对应的导入映射
    fixes = [
        # ui/widgets/ 中的文件
        ("ui/widgets/graphics_items.py", {
            "from common.ui_constants import": "from ..common.ui_constants import",
            "from common.ui_utils import": "from ..common.ui_utils import",
            "from data.data_synchronizer import": "from ...data.data_synchronizer import"
        }),
        ("ui/widgets/sidebar_panel.py", {
            "from common.ui_constants import": "from ..common.ui_constants import", 
            "from common.ui_utils import": "from ..common.ui_utils import",
            "from core.main_window import": "from ...core.main_window import"
        }),
        ("ui/widgets/right_panel.py", {
            "from common.ui_constants import": "from ..common.ui_constants import",
            "from common.ui_utils import": "from ..common.ui_utils import",
            "from imaging.image_manager import": "from ...imaging.image_manager import"
        }),
        ("ui/widgets/image_control_widget.py", {
            "from common.ui_constants import": "from ..common.ui_constants import",
            "from imaging.image_manager import": "from ...imaging.image_manager import"
        }),
        ("ui/widgets/sidebar_panel_extension.py", {
            "from common.ui_constants import": "from ..common.ui_constants import"
        }),
        
        # computation/ 中的文件  
        ("computation/worker_thread.py", {
            "from core.interfaces import": "from ..core.interfaces import",
            "from backends.sdf_backend import": "from ..backends.sdf_backend import"
        }),
        ("computation/temperature_model_interface.py", {
            "from core.interfaces import": "from ..core.interfaces import"
        }),
        
        # imaging/ 中的文件
        ("imaging/image_manager.py", {
            "from core.interfaces import": "from ..core.interfaces import",
            "from common.ui_constants import": "from ..ui.common.ui_constants import"
        }),
        ("imaging/image_integration_interface.py", {
            "from common.ui_constants import": "from ..ui.common.ui_constants import",
            "from common.ui_utils import": "from ..ui.common.ui_utils import"
        }),
        
        # backends/ 中的文件
        ("backends/sdf_backend.py", {
            "from core.interfaces import": "from ..core.interfaces import"
        }),
        ("backends/thermal_backend.py", {
            "from base_backend import": "from .base_backend import"
        }),
        ("backends/pod_temperature_backend.py", {
            "from base_backend import": "from .base_backend import"
        }),
        ("backends/voronoi_backend.py", {
            "from base_backend import": "from .base_backend import"
        }),
    ]
    
    for file_path, import_mappings in fixes:
        full_path = ui_dir / file_path
        if full_path.exists():
            fix_file_imports(full_path, import_mappings)

def fix_file_imports(file_path, import_mappings):
    """修复单个文件的导入"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # 应用映射
        for old_import, new_import in import_mappings.items():
            content = content.replace(old_import, new_import)
        
        # 写回文件（如果有变化）
        if content != original_content:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ 修复导入: {file_path.name}")
            return True
        return False
        
    except Exception as e:
        print(f"❌ 修复失败 {file_path}: {e}")
        return False

def main():
    """主函数"""
    print("🔧 开始彻底修复所有导入...")
    fix_imports_thoroughly()
    print("✅ 修复完成")

if __name__ == "__main__":
    main()
