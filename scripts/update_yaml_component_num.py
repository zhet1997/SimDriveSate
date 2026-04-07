#!/usr/bin/env python3
"""从文件名中提取数字并更新YAML配置中的component_num和num_sdf_channels"""

import re
from pathlib import Path
import yaml

# 配置
TARGET_DIR = Path("/data/wqn/datasets/dataset_20251212")
PATTERN = r"config_source_(\d+)\.yaml"

def update_yaml_file(yaml_path: Path, num: int):
    """读取YAML，更新数字，保存"""
    # 尝试多种编码
    for encoding in ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'latin1']:
        try:
            with open(yaml_path, 'r', encoding=encoding) as f:
                data = yaml.safe_load(f)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    else:
        print(f"  跳过（编码错误）: {yaml_path.name}")
        return
    
    # 更新三个字段
    if 'component' in data and 'component_num' in data['component']:
        data['component']['component_num']['min'] = num
        data['component']['component_num']['max'] = num
    
    if 'postprocessing' in data:
        data['postprocessing']['num_sdf_channels'] = num
    
    # 保存
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f"  已更新: {yaml_path.name} -> component_num={num}")

def main():
    yaml_files = list(TARGET_DIR.glob("config_source_*.yaml"))
    
    if not yaml_files:
        print(f"未找到匹配的YAML文件: {TARGET_DIR}")
        return
    
    print(f"找到 {len(yaml_files)} 个文件")
    print()
    
    for yaml_path in sorted(yaml_files):
        match = re.search(PATTERN, yaml_path.name)
        if match:
            num = int(match.group(1))
            update_yaml_file(yaml_path, num)
    
    print()
    print("完成")

if __name__ == "__main__":
    main()

