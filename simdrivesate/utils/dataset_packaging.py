"""
数据集打包工具 - G-U-T格式

将样本数据打包为H5格式，包含三个独立数据块：
- G数据 (N, H, W, 4): 通用全场参数 [cooling_sdf, cooling_temp, coord_x, coord_y]
- U数据 (N, H, W, k): 功率调制SDF [pmsdf的k个通道]
- T数据 (N, H, W, 1): 温度场输出

功能：
- 样本扫描和收集
- G-U-T三数据块处理
- H5格式打包和加载
- 简化的元数据管理
"""



import json
import numpy as np
import h5py
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

from simdrivesate.utils.sample_io import get_existing_sample_ids


    # 简单的样本验证函数
def validate_sample_data(sample_dir, require_outputs=True):
    """验证样本数据是否完整"""
    sample_dir = Path(sample_dir)
    required_files = ['heat_source.npy']  # 基础必需文件
    
    # 检查配置文件（优先新格式，回退到旧格式）
    config_file = None
    if (sample_dir / 'sample_definition.json').exists():
        config_file = 'sample_definition.json'
    else:
        return False, "缺少配置文件: sample_definition.json"
    
    # 检查输出文件（可选）
    if require_outputs:
        required_files.append('temperature.npy')
    
    for file_name in required_files:
        if not (sample_dir / file_name).exists():
            return False, f"缺少文件: {file_name}"
    
    return True, f"样本数据完整 (配置: {config_file})"



def process_single_sample(
    sample_dir: Path,
    input_channels: Optional[List[str]] = None,
    output_channels: Optional[List[str]] = None,
    require_outputs: bool = True
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool, str]:
    """
    处理单个样本，生成机器学习输入输出格式
    
    Args:
        sample_dir: 样本目录
        input_channels: 输入通道列表，None则使用默认配置
        output_channels: 输出通道列表，None则使用默认配置
        require_outputs: 是否要求输出文件，False时支持输入-only模式
    
    Returns:
        Tuple: (inputs, outputs, success, message)
            - inputs: shape (H, W, C_in) 输入数组
            - outputs: shape (H, W, C_out) 输出数组（require_outputs=False时为None）
            - success: 是否成功
            - message: 消息
    
    Default channels:
        - inputs: [component_sdf, component_power, cooling_sdf, cooling_temp, coord_x, coord_y]
        - outputs: [temperature] (仅在require_outputs=True时)
    """
    sample_dir = Path(sample_dir)
        
    # 默认通道配置（元件SDF放在最后）
    if input_channels is None:
        input_channels = [
            'component_power',    # Channel 0: 元件功率密度 (物理量)
            'cooling_sdf',        # Channel 1: 散热窗SDF (几何信息)
            'cooling_temp',       # Channel 2: 散热窗温度 (边界条件)
            'coord_x',            # Channel 3: 坐标X (位置信息)
            'coord_y',            # Channel 4: 坐标Y (位置信息)
            'component_sdf'       # Channel 5+: 元件SDF (可能多通道)
        ]
    
    if output_channels is None and require_outputs:
        output_channels = ['temperature']
    
    # 读取配置文件（优先新格式，回退到旧格式）
    config_file = None
    if (sample_dir / 'sample_definition.json').exists():
        config_file = sample_dir / 'sample_definition.json'
    else:
        return None, None, False, "缺少配置文件: sample_definition.json 或 sample_info.json"
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # 从不同格式获取boundary_temperature
    if 'solver_config' in config and 'boundary_temperature' in config['solver_config']:
        boundary_temperature = config['solver_config']['boundary_temperature']
    else:
        boundary_temperature = config.get('boundary_temperature', 273.15)
    
    # 通道名称到文件名的映射        
    channel_file_map = {
        'component_power': 'heat_source.npy',
        'cooling_sdf': 'cooling_sdf.npy',
        'cooling_mask': 'cooling_mask.npy',
        'coord_x': 'coord_x.npy',
        'coord_y': 'coord_y.npy',
        'temperature': 'temperature.npy'
    }
    
    # 加载输入通道
    input_arrays = []
    for channel_name in input_channels:
        if channel_name == 'cooling_temp':
            cooling_temp = np.full((256, 256), boundary_temperature, dtype=np.float32)
            input_arrays.append(cooling_temp)
        elif channel_name == 'component_sdf':
            # 特殊处理：component_sdf通道（支持多通道）
            sdf_files = list(sample_dir.glob('sdf*.npy'))
            if not sdf_files:
                return None, None, False, "缺少SDF文件"
            
            # 优先使用多通道文件
            multi_channel_files = [f for f in sdf_files if '_' in f.stem]
            if multi_channel_files:
                # 使用通道数最多的
                sdf_file = max(multi_channel_files, key=lambda f: int(f.stem.split('_')[1].rstrip('c')))
            else:
                sdf_file = sample_dir / 'sdf.npy'
            
            sdf_data = np.load(sdf_file).astype(np.float32)
            
            # 确保形状一致
            if sdf_data.ndim == 2:
                sdf_data = sdf_data[:, :, np.newaxis]     
                input_arrays.append(sdf_data)
            elif sdf_data.ndim == 3:
                # 将 (H, W, C) 拆分成 C 个 (H, W)
                for i in range(sdf_data.shape[2]):
                    input_arrays.append(sdf_data[:, :, i])
        else:
            # 常规通道：从文件加载
            file_path = sample_dir / channel_file_map.get(channel_name)
            if not file_path.exists():
                return None, None, False, f"文件不存在: {file_path}"
            
            data = np.load(file_path).astype(np.float32)
            input_arrays.append(data)
    
    # 加载输出通道（仅在require_outputs=True时）
    output_arrays = []
    if require_outputs:
        for channel_name in output_channels:
            file_path = sample_dir / channel_file_map.get(channel_name) 
            if not file_path.exists():
                return None, None, False, f"输出文件不存在: {file_path}"
            data = np.load(file_path).astype(np.float32)
            output_arrays.append(data)
    
    # 组装输入输出
    inputs = np.stack(input_arrays, axis=-1)  # Shape: (H, W, C_in)
    if output_arrays:
        outputs = np.stack(output_arrays, axis=-1)  # Shape: (H, W, C_out)
    else:
        outputs = None  # 输入-only模式
    
    return inputs, outputs, True, "处理成功"



def collect_and_package_dataset(
    root_dir: Path,
    output_dir: Path,
    dataset_name: str = "heat_dataset",
    sample_ids: Optional[List[int]] = None,
    require_outputs: bool = True,
    save_h5: bool = True,
    **process_kwargs
) -> Dict[str, Any]:
    """
    批量收集并打包数据集
    
    Args:
        root_dir: 样本根目录
        output_dir: 输出目录
        dataset_name: 数据集名称（不含扩展名）
        sample_ids: 样本ID列表，None则自动扫描
        require_outputs: 是否要求输出文件（temperature.npy），False时支持输入-only
        save_h5: 是否保存h5格式
        **process_kwargs: 传递给process_single_sample的参数
    
    Returns:
        Dict[str, Any]: 打包统计信息
    """

    
    root_dir = Path(root_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化日志
    log_file = output_dir / f"{dataset_name}_log.txt"
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"数据集打包日志 - {dataset_name}\n")
        f.write("=" * 60 + "\n")
    
    logger.info(f"开始数据集打包: {dataset_name}")
    
    # 获取样本ID列表
    if sample_ids is None:
        sample_ids = get_existing_sample_ids(root_dir)
    
    logger.info(f"发现 {len(sample_ids)} 个样本文件夹")
    
    # 使用所有样本（不进行验证）
    valid_samples = sample_ids
    
    # 分析边界温度
    # temperatures, temp_valid_samples = analyze_boundary_temperatures(root_dir, valid_samples)
    
    # 批量保存数据集
    stats = {
        'total_samples': len(sample_ids),
        'valid_samples': len(sample_ids),
        'invalid_samples': 0,
        'successful_saves': 0,
        'failed_saves': 0,
        'output_files': []
    }
    
    logger.info("开始保存数据集...")
    # 保存为H5格式
    h5_file = output_dir / f"{dataset_name}.h5"
    stats['output_files'].append(str(h5_file))
    
    with h5py.File(h5_file, 'w') as h5f:
        # 创建数据集（预分配空间）
        first_sample_dir = root_dir / f"sample_{valid_samples[0]:04d}"
        sample_inputs, sample_outputs, success, _ = process_single_sample(
            first_sample_dir, require_outputs=require_outputs, **process_kwargs
        )
        
        if not success:
            logger.error(f"无法处理第一个样本，跳过H5保存")
        else:
            input_shape = sample_inputs.shape
            if sample_outputs is not None:
                output_shape = sample_outputs.shape
            else:
                output_shape = None  # 输入-only模式
            
            inputs_dataset = h5f.create_dataset(
                'inputs', 
                (len(valid_samples), *input_shape), 
                dtype=np.float32
            )
            
            # 只在有输出时创建outputs数据集
            outputs_dataset = None
            if require_outputs:
                outputs_dataset = h5f.create_dataset(
                    'outputs',
                    (len(valid_samples), *output_shape),
                    dtype=np.float32
                )
            
            # 创建sample_ids数据集
            sample_ids_dataset = h5f.create_dataset(
                'sample_ids',
                (len(valid_samples),),
                dtype=np.int32
            )
            # 写入sample_ids
            sample_ids_dataset[:] = valid_samples

            
            # 添加元数据
            input_channels = process_kwargs.get('input_channels', [
                "component_sdf", "component_power", "cooling_sdf", 
                "cooling_temp", "coord_x", "coord_y"
            ])
            output_channels = process_kwargs.get('output_channels', ["temperature"])
            
            h5f.attrs['description'] = f"Heat simulation dataset - {dataset_name}"
            h5f.attrs['input_channels'] = input_channels
            h5f.attrs['output_channels'] = output_channels
            h5f.attrs['total_samples'] = len(valid_samples)
            h5f.attrs['grid_size'] = f"{input_shape[0]}x{input_shape[1]}"
            if output_shape is not None:
                h5f.attrs['num_output_channels'] = output_shape[2] if len(output_shape) > 2 else 1
            else:
                h5f.attrs['num_output_channels'] = 0  # 输入-only模式
            
            # 逐个处理并写入数据
            successful_count = 0
            for idx, sample_id in enumerate(tqdm(valid_samples, desc="保存H5数据")):
                sample_dir = root_dir / f"sample_{sample_id:04d}"
                
                inputs, outputs, success, message = process_single_sample(
                    sample_dir, require_outputs=require_outputs, **process_kwargs
                )
                
                if success:
                    inputs_dataset[idx] = inputs
                    if outputs_dataset is not None and outputs is not None:
                        outputs_dataset[idx] = outputs
                    successful_count += 1
                else:
                    with open(log_file, 'a', encoding='utf-8') as f:
                        f.write(f"数据集处理失败 - Sample {sample_id}: {message}\n")
                    stats['failed_saves'] += 1
            
            stats['successful_saves'] = successful_count
        logger.info(f"H5文件已保存: {h5_file}")
    
    
    # 生成最终报告
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "=" * 60 + "\n")
        f.write("最终统计报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"总样本数: {stats['total_samples']}\n")
        f.write(f"成功保存: {stats['successful_saves']}\n")
        f.write(f"输出文件:\n")
        for output_file in stats['output_files']:
            f.write(f"  - {output_file}\n")
    
    logger.info("=" * 60)
    logger.info(f"数据集打包完成: {dataset_name}")
    logger.info(f"总样本数: {stats['total_samples']}")
    logger.info(f"成功保存: {stats['successful_saves']}")
    logger.info(f"日志文件: {log_file}")
    logger.info("=" * 60)
    
    return stats


def load_h5_dataset(h5_file: Path, load_metadata: bool = True) -> Dict[str, Any]:
    """
    加载H5格式数据集
    
    Args:
        h5_file: H5文件路径
        load_metadata: 是否加载元数据
    
    Returns:
        Dict[str, Any]: 包含inputs, outputs, sample_ids等的字典
    """
    h5_file = Path(h5_file)
    
    if not h5_file.exists():
        raise FileNotFoundError(f"H5文件不存在: {h5_file}")
    
    dataset = {}
    
    with h5py.File(h5_file, 'r') as h5f:
        # 加载数据
        dataset['inputs'] = h5f['inputs'][:]
        dataset['sample_ids'] = h5f['sample_ids'][:]
        
        # 检查是否有输出数据
        if 'outputs' in h5f:
            dataset['outputs'] = h5f['outputs'][:]
        else:
            dataset['outputs'] = None  # 输入-only模式
        
        
        # 加载元数据
        if load_metadata:
            metadata = {}
            for key, value in h5f.attrs.items():
                metadata[key] = value
            dataset['metadata'] = metadata
    
    logger.info(f"加载H5数据集: {h5_file}")
    logger.info(f"  样本数: {len(dataset['sample_ids'])}")
    logger.info(f"  输入形状: {dataset['inputs'].shape}")
    
    if dataset['outputs'] is not None:
        logger.info(f"  输出形状: {dataset['outputs'].shape}")
    else:
        logger.info(f"  输出形状: 无 (输入-only模式)")
    
    return dataset

