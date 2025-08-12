#!/usr/bin/env python3
"""
项目重组脚本 - 完成剩余的文件移动和导入路径更新
"""

import os
import re
import shutil
from pathlib import Path

# 当前UI目录
UI_DIR = Path(__file__).parent

def move_remaining_files():
    """移动剩余的文件到正确位置"""
    
    # 移动UI通用文件到ui/common/
    ui_common_files = ['ui_constants.py', 'ui_utils.py']
    for file in ui_common_files:
        if (UI_DIR / file).exists():
            shutil.move(UI_DIR / file, UI_DIR / 'ui' / 'common' / file)
            print(f"✅ 移动 {file} 到 ui/common/")
    
    # 移动图像处理文件到imaging/
    imaging_files = ['image_manager.py', 'image_integration_interface.py']
    for file in imaging_files:
        if (UI_DIR / file).exists():
            shutil.move(UI_DIR / file, UI_DIR / 'imaging' / file)
            print(f"✅ 移动 {file} 到 imaging/")
    
    # 移动计算相关文件到computation/
    computation_files = ['worker_thread.py', 'temperature_model_interface.py']
    for file in computation_files:
        if (UI_DIR / file).exists():
            shutil.move(UI_DIR / file, UI_DIR / 'computation' / file)
            print(f"✅ 移动 {file} 到 computation/")
    
    # 移动sdf_backend.py到backends/
    if (UI_DIR / 'sdf_backend.py').exists():
        shutil.move(UI_DIR / 'sdf_backend.py', UI_DIR / 'backends' / 'sdf_backend.py')
        print(f"✅ 移动 sdf_backend.py 到 backends/")

def update_file_imports(file_path, import_mappings):
    """更新文件中的导入路径"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        for old_import, new_import in import_mappings.items():
            # 精确匹配导入语句
            pattern = re.escape(old_import)
            content = re.sub(pattern, new_import, content)
        
        if content != original_content:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ 更新导入: {file_path.name}")
        
    except Exception as e:
        print(f"❌ 更新导入失败 {file_path}: {e}")

def update_all_imports():
    """更新所有文件的导入路径"""
    
    # UI widgets 导入映射
    ui_widget_mappings = {
        'from ui_constants import': 'from common.ui_constants import',
        'from ui_utils import': 'from common.ui_utils import',
        'from data_synchronizer import': 'from data.data_synchronizer import',
        'from component_manager import': 'from data.component_manager import',
        'from image_manager import': 'from imaging.image_manager import',
        'from worker_thread import': 'from computation.worker_thread import',
        'from temperature_model_interface import': 'from computation.temperature_model_interface import',
    }
    
    # UI common 导入映射
    ui_common_mappings = {
        # ui_utils.py不需要特殊导入更新
    }
    
    # Imaging 导入映射 
    imaging_mappings = {
        'from ui_constants import': 'from ui.common.ui_constants import',
        'from ui_utils import': 'from ui.common.ui_utils import',
    }
    
    # Computation 导入映射
    computation_mappings = {
        'from interfaces import': 'from core.interfaces import',
        'from sdf_backend import': 'from backends.sdf_backend import',
        'from temperature_model_interface import': 'from temperature_model_interface import',
    }
    
    # Backends 导入映射
    backends_mappings = {
        'from interfaces import': 'from core.interfaces import',
    }
    
    # 更新各目录下的文件
    directories_mappings = [
        (UI_DIR / 'ui' / 'widgets', ui_widget_mappings),
        (UI_DIR / 'ui' / 'common', ui_common_mappings),
        (UI_DIR / 'imaging', imaging_mappings),
        (UI_DIR / 'computation', computation_mappings),
        (UI_DIR / 'backends', backends_mappings),
    ]
    
    for directory, mappings in directories_mappings:
        if directory.exists():
            for py_file in directory.glob('*.py'):
                if py_file.name != '__init__.py':
                    update_file_imports(py_file, mappings)

def update_interfaces_import():
    """更新backends中interfaces的导入"""
    interfaces_mapping = {
        'from interfaces import ComputationBackend': 'from core.interfaces import ComputationBackend'
    }
    
    backends_dir = UI_DIR / 'backends'
    if backends_dir.exists():
        sdf_backend_file = backends_dir / 'sdf_backend.py'
        if sdf_backend_file.exists():
            update_file_imports(sdf_backend_file, interfaces_mapping)

def create_startup_script():
    """创建新的启动脚本"""
    startup_content = '''#!/usr/bin/env python3
"""
项目启动脚本 - 重组后的入口点
"""

import sys
from pathlib import Path

# 添加UI目录到Python路径
ui_dir = Path(__file__).parent
if str(ui_dir) not in sys.path:
    sys.path.insert(0, str(ui_dir))

# 导入并运行主程序
from app.main_entry import main

if __name__ == "__main__":
    main()
'''
    
    startup_path = UI_DIR / 'run_app.py'
    with open(startup_path, 'w', encoding='utf-8') as f:
        f.write(startup_content)
    
    # 使脚本可执行
    os.chmod(startup_path, 0o755)
    print(f"✅ 创建启动脚本: {startup_path}")

def main():
    """主函数"""
    print("🚀 开始项目重组...")
    
    print("\n📁 移动剩余文件...")
    move_remaining_files()
    
    print("\n🔧 更新导入路径...")
    update_all_imports()
    update_interfaces_import()
    
    print("\n📄 创建启动脚本...")
    create_startup_script()
    
    print("\n✅ 项目重组完成！")
    print("📌 请使用以下命令测试项目：")
    print("   cd UI && python run_app.py")

if __name__ == "__main__":
    main()
