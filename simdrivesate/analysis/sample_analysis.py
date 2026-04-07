import logging
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np
import json
from simdrivesate.utils import get_existing_sample_ids

logger = logging.getLogger(__name__)

def analyze_boundary_temperatures(
    root_dir: Path,
    sample_ids: Optional[List[int]] = None
) -> Tuple[np.ndarray, List[int]]:
    """
    分析所有样本的boundary_temperature分布
    
    Args:
        root_dir: 数据集根目录
        sample_ids: 样本ID列表，None则自动扫描
    
    Returns:
        Tuple[np.ndarray, List[int]]: (温度数组, 有效样本ID列表)
    """
    root_dir = Path(root_dir)
    
    if sample_ids is None:
        sample_ids = get_existing_sample_ids(root_dir)
    
    temperatures = []
    valid_samples = []
    
    logger.info(f"分析boundary_temperature分布，共 {len(sample_ids)} 个样本")
    
    for sample_id in sample_ids:
        sample_dir = root_dir / f"sample_{sample_id:04d}"
        
        try:
            # 读取配置文件获取boundary_temperature（优先新格式）
            config_file = None
            if (sample_dir / 'sample_definition.json').exists():
                config_file = sample_dir / 'sample_definition.json'
            elif (sample_dir / 'sample_info.json').exists():
                config_file = sample_dir / 'sample_info.json'
            else:
                logger.warning(f"样本 {sample_id} 缺少配置文件")
                continue
            
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # 从不同格式获取boundary_temperature
            if 'solver_config' in config and 'boundary_temperature' in config['solver_config']:
                boundary_temp = config['solver_config']['boundary_temperature']
            else:
                boundary_temp = config.get('boundary_temperature', 0.0)
            
            temperatures.append(boundary_temp)
            valid_samples.append(sample_id)
            
        except Exception as e:
            logger.warning(f"读取样本 {sample_id} 失败: {str(e)}")
            continue
    
    temperatures = np.array(temperatures)
    logger.info(f"成功分析 {len(valid_samples)} 个样本的边界温度")
    
    return temperatures, valid_samples


def analyze_sdf_channels(input_dir: Path, sample_ids: list) -> dict:
    """
    分析SDF通道信息
    
    Args:
        input_dir: 输入目录
        sample_ids: 样本ID列表
    
    Returns:
        包含SDF通道信息的字典
    """
    try:
        import numpy as np
        
        # 检查第一个样本的SDF文件
        first_sample_dir = input_dir / f"sample_{sample_ids[0]:04d}"
        sdf_files = list(first_sample_dir.glob('sdf*.npy'))
        
        if not sdf_files:
            logger.warning("未找到SDF文件")
            return None
        
        # 优先使用多通道文件
        multi_channel_files = [f for f in sdf_files if '_' in f.stem]
        if multi_channel_files:
            # 使用通道数最多的
            sdf_file = max(multi_channel_files, key=lambda f: int(f.stem.split('_')[1].rstrip('c')))
            sdf_file_pattern = sdf_file.name
            # 提取通道数
            try:
                component_sdf_channels = int(sdf_file.stem.split('_')[1].rstrip('c'))
            except:
                component_sdf_channels = 1
        else:
            sdf_file = first_sample_dir / 'sdf.npy'
            sdf_file_pattern = 'sdf.npy'
            component_sdf_channels = 1
        
        # 加载SDF数据检查形状
        sdf_data = np.load(sdf_file)
        if sdf_data.ndim == 3:
            actual_channels = sdf_data.shape[2]
        else:
            actual_channels = 1
        
        # 计算总输入通道数
        # 默认通道: component_power, cooling_sdf, cooling_temp, coord_x, coord_y = 5个
        # 加上元件SDF通道数
        total_input_channels = 5 + component_sdf_channels
        
        return {
            'component_sdf_channels': component_sdf_channels,
            'total_input_channels': total_input_channels,
            'sdf_file_pattern': sdf_file_pattern,
            'actual_sdf_shape': sdf_data.shape
        }
        
    except Exception as e:
        logger.warning(f"分析SDF通道信息失败: {str(e)}")
        return None