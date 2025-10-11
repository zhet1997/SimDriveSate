#!/usr/bin/env python3
"""
安装验证脚本 - 2D Satellite Layout Visualization
检查所有必需的依赖包是否正确安装
"""

import sys
import importlib

def check_package(package_name, import_name=None, min_version=None):
    """检查包是否安装并获取版本信息"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = importlib.import_module(import_name)
        
        # 获取版本信息
        if hasattr(module, '__version__'):
            version = module.__version__
        elif package_name == 'PyQt6':
            version = module.PYQT_VERSION_STR
        else:
            version = '可用'
        
        # 检查最小版本要求
        status = '✅'
        if min_version and hasattr(module, '__version__'):
            from packaging import version as pkg_version
            if pkg_version.parse(module.__version__) < pkg_version.parse(min_version):
                status = '⚠️'
                version += f' (需要 >={min_version})'
        
        return status, version
        
    except ImportError:
        return '❌', '未安装'

def main():
    """主验证函数"""
    print("2D Satellite Layout Visualization - 依赖检查")
    print("=" * 60)
    print(f"Python版本: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    print()
    
    # 必需依赖列表
    required_packages = [
        ('PyQt6', 'PyQt6.QtCore', '6.4.0'),
        ('numpy', 'numpy', '1.21.0'),
        ('scipy', 'scipy', '1.7.0'),
        ('matplotlib', 'matplotlib', '3.5.0'),
        ('PyYAML', 'yaml', '6.0'),
        ('scikit-learn', 'sklearn', '1.0.0'),
        ('pandas', 'pandas', '1.3.0'),
        ('pymoo', 'pymoo', '0.6.0'),
    ]
    
    # 可选依赖列表
    optional_packages = [
        ('dolfinx', 'dolfinx', None),
        ('torch', 'torch', None),
    ]
    
    print("必需依赖:")
    print("-" * 40)
    all_required_ok = True
    
    for pkg_name, import_name, min_ver in required_packages:
        status, version = check_package(pkg_name, import_name, min_ver)
        print(f"{status} {pkg_name:15} : {version}")
        if status == '❌':
            all_required_ok = False
    
    print()
    print("可选依赖:")
    print("-" * 40)
    
    for pkg_name, import_name, min_ver in optional_packages:
        status, version = check_package(pkg_name, import_name, min_ver)
        print(f"{status} {pkg_name:15} : {version}")
    
    print()
    print("=" * 60)
    
    if all_required_ok:
        print("🎉 所有必需依赖都已正确安装!")
        print()
        print("可以运行以下命令启动应用:")
        print("  cd UI")
        print("  python run_app.py")
    else:
        print("⚠️  部分必需依赖缺失!")
        print()
        print("请运行以下命令安装缺失的依赖:")
        print("  pip install -r requirements.txt")
    
    print()
    print("如需帮助，请查看 INSTALL.md 文件")

if __name__ == "__main__":
    main()
