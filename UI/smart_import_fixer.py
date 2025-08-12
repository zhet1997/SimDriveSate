#!/usr/bin/env python3
"""
智能导入修复脚本 - 彻底解决所有导入问题
"""

import os
import re
import ast
from pathlib import Path
from typing import List, Dict, Set, Tuple

class SmartImportFixer:
    """智能导入修复器"""
    
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.module_map = self._build_module_map()
        self.fixed_files = []
        
    def _build_module_map(self) -> Dict[str, str]:
        """构建模块映射表"""
        module_map = {}
        
        # 扫描所有Python文件，建立模块名到路径的映射
        for py_file in self.root_dir.rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue
                
            rel_path = py_file.relative_to(self.root_dir)
            
            # 计算模块路径
            if py_file.name == "__init__.py":
                # __init__.py对应其目录名
                module_parts = rel_path.parent.parts
            else:
                # 普通文件对应文件名（去掉.py）
                module_parts = rel_path.with_suffix('').parts
            
            if module_parts:
                module_name = '.'.join(module_parts)
                module_map[py_file.name.replace('.py', '')] = module_name
                
        return module_map
    
    def fix_all_imports(self):
        """修复所有导入问题"""
        print("🔧 开始智能修复所有导入问题...")
        
        # 1. 修复普通Python文件
        for py_file in self.root_dir.rglob("*.py"):
            if "__pycache__" in str(py_file) or py_file.name in ["smart_import_fixer.py", "fix_imports.py", "fix_all_imports.py"]:
                continue
            self._fix_file_imports(py_file)
        
        print(f"✅ 完成修复，共处理 {len(self.fixed_files)} 个文件")
        
    def _fix_file_imports(self, file_path: Path):
        """修复单个文件的导入"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original_content = content
            
            # 获取文件在项目中的相对位置
            rel_path = file_path.relative_to(self.root_dir)
            
            # 修复不同类型的导入
            content = self._fix_relative_imports(content, rel_path)
            content = self._fix_dynamic_imports(content, rel_path)
            content = self._fix_conditional_imports(content, rel_path)
            
            # 如果有变化则写回文件
            if content != original_content:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"  ✅ 修复: {file_path.name}")
                self.fixed_files.append(str(file_path))
                
        except Exception as e:
            print(f"  ❌ 修复失败 {file_path}: {e}")
    
    def _fix_relative_imports(self, content: str, rel_path: Path) -> str:
        """修复相对导入"""
        # 计算当前文件所在的模块路径
        if rel_path.name == "__init__.py":
            current_module_parts = rel_path.parent.parts
        else:
            current_module_parts = rel_path.parent.parts
        
        # 修复各种相对导入模式
        patterns = [
            # from ...module import something
            (r'from \.\.\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*) import', self._replace_triple_dot),
            # from ..module import something  
            (r'from \.\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*) import', self._replace_double_dot),
            # from .module import something
            (r'from \.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*) import', self._replace_single_dot),
        ]
        
        for pattern, replacer in patterns:
            content = re.sub(pattern, lambda m: replacer(m, current_module_parts), content)
        
        return content
    
    def _replace_triple_dot(self, match, current_parts):
        """替换三点相对导入"""
        module_name = match.group(1)
        if len(current_parts) >= 2:
            # 从当前位置向上两级
            target_parts = current_parts[:-2] if len(current_parts) > 2 else []
            if target_parts:
                return f"from {'.'.join(target_parts)}.{module_name} import"
            else:
                return f"from {module_name} import"
        return f"from {module_name} import"
    
    def _replace_double_dot(self, match, current_parts):
        """替换两点相对导入"""
        module_name = match.group(1)
        if len(current_parts) >= 1:
            # 从当前位置向上一级
            target_parts = current_parts[:-1] if len(current_parts) > 1 else []
            if target_parts:
                return f"from {'.'.join(target_parts)}.{module_name} import"
            else:
                return f"from {module_name} import"
        return f"from {module_name} import"
    
    def _replace_single_dot(self, match, current_parts):
        """替换单点相对导入"""
        module_name = match.group(1)
        if current_parts:
            return f"from {'.'.join(current_parts)}.{module_name} import"
        return f"from {module_name} import"
    
    def _fix_dynamic_imports(self, content: str, rel_path: Path) -> str:
        """修复动态导入（代码中的import语句）"""
        current_module_parts = rel_path.parent.parts
        
        # 修复动态导入中的相对路径
        dynamic_patterns = [
            # from ...module import 形式的动态导入
            (r'(\s+from\s+)\.\.\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\s+(import)', 
             lambda m: self._replace_dynamic_triple_dot(m, current_module_parts)),
            (r'(\s+from\s+)\.\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\s+(import)', 
             lambda m: self._replace_dynamic_double_dot(m, current_module_parts)),
            (r'(\s+from\s+)\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\s+(import)', 
             lambda m: self._replace_dynamic_single_dot(m, current_module_parts)),
        ]
        
        for pattern, replacer in dynamic_patterns:
            content = re.sub(pattern, replacer, content)
        
        return content
    
    def _replace_dynamic_triple_dot(self, match, current_parts):
        """替换动态三点导入"""
        prefix = match.group(1)
        module_name = match.group(2)
        suffix = match.group(3)
        
        if len(current_parts) >= 2:
            target_parts = current_parts[:-2] if len(current_parts) > 2 else []
            if target_parts:
                return f"{prefix}{'.'.join(target_parts)}.{module_name} {suffix}"
            else:
                return f"{prefix}{module_name} {suffix}"
        return f"{prefix}{module_name} {suffix}"
    
    def _replace_dynamic_double_dot(self, match, current_parts):
        """替换动态两点导入"""
        prefix = match.group(1)
        module_name = match.group(2)
        suffix = match.group(3)
        
        if len(current_parts) >= 1:
            target_parts = current_parts[:-1] if len(current_parts) > 1 else []
            if target_parts:
                return f"{prefix}{'.'.join(target_parts)}.{module_name} {suffix}"
            else:
                return f"{prefix}{module_name} {suffix}"
        return f"{prefix}{module_name} {suffix}"
    
    def _replace_dynamic_single_dot(self, match, current_parts):
        """替换动态单点导入"""
        prefix = match.group(1)
        module_name = match.group(2)
        suffix = match.group(3)
        
        if current_parts:
            return f"{prefix}{'.'.join(current_parts)}.{module_name} {suffix}"
        return f"{prefix}{module_name} {suffix}"
    
    def _fix_conditional_imports(self, content: str, rel_path: Path) -> str:
        """修复条件导入和异常处理中的导入"""
        # 这个方法处理try-except块中的导入和if条件中的导入
        current_module_parts = rel_path.parent.parts
        
        # 处理try-except中的相对导入
        try_except_pattern = r'(try:\s*\n[^}]*?from\s+)\.\.?\.?([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\s+(import[^}]*?except)'
        
        def replace_try_import(match):
            prefix = match.group(1)
            module_name = match.group(2)
            suffix = match.group(3)
            
            # 简单处理：移除相对导入的点
            return f"{prefix}{module_name} {suffix}"
        
        content = re.sub(try_except_pattern, replace_try_import, content, flags=re.DOTALL)
        
        return content

def main():
    """主函数"""
    ui_dir = Path(__file__).parent
    
    fixer = SmartImportFixer(ui_dir)
    fixer.fix_all_imports()
    
    print("\n🎉 智能导入修复完成！")

if __name__ == "__main__":
    main()
