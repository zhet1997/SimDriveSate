#!/usr/bin/env python3
"""
修复所有相对导入为绝对导入
"""

import os
import re
from pathlib import Path

def fix_imports_in_file(file_path):
    """修复单个文件中的导入"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # 修复相对导入模式
        patterns = [
            # 三级相对导入
            (r'from \.\.\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*) import', r'from \1 import'),
            # 二级相对导入
            (r'from \.\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*) import', r'from \1 import'),
            # 一级相对导入
            (r'from \.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*) import', r'from \1 import'),
        ]
        
        for pattern, replacement in patterns:
            content = re.sub(pattern, replacement, content)
        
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
    ui_dir = Path(__file__).parent
    
    print("🔧 开始修复所有相对导入...")
    
    fixed_count = 0
    
    # 遍历所有Python文件
    for py_file in ui_dir.rglob("*.py"):
        # 跳过__pycache__目录
        if "__pycache__" in str(py_file):
            continue
        # 跳过这个脚本本身
        if py_file.name == "fix_imports.py":
            continue
            
        if fix_imports_in_file(py_file):
            fixed_count += 1
    
    print(f"\n✅ 修复完成，共修复 {fixed_count} 个文件")

if __name__ == "__main__":
    main()
