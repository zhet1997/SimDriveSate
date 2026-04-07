#!/usr/bin/env python
"""
多通道散热SDF数据集打包脚本（简化版）

直接从已预处理的.npy文件打包成H5格式，无需依赖完整模块结构。
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import h5py
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_sample_ids(samples_dir: Path) -> List[int]:
    """获取样本ID列表"""
    sample_ids = []
    for item in samples_dir.iterdir():
        if item.is_dir() and item.name.startswith('sample_'):
            try:
                sid = int(item.name.replace('sample_', ''))
                sample_ids.append(sid)
            except ValueError:
                continue
    return sorted(sample_ids)


def load_sample_data(sample_dir: Path, num_cooling_channels: int = 2) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[float], bool, str]:
    """
    加载单个样本的数据
    
    Returns:
        G_data: (H, W, m+3) - m个cooling_sdf通道 + cooling_temp + coord_x + coord_y
        U_data: (H, W, k) - PMSDF
        T_data: (H, W, 1) - 温度场
        boundary_temp: 边界温度
        success: 是否成功
        error_msg: 错误信息
    """
    try:
        # 加载冷却SDF（多通道）
        cooling_sdf_path = sample_dir / f'cooling_sdf_{num_cooling_channels}c.npy'
        if not cooling_sdf_path.exists():
            # 回退到单通道
            cooling_sdf_path = sample_dir / 'cooling_sdf.npy'
            if not cooling_sdf_path.exists():
                return None, None, None, None, False, "cooling_sdf not found"
        
        cooling_sdf = np.load(cooling_sdf_path)  # (H, W) or (H, W, m)
        
        # 加载温度场
        temp_path = sample_dir / 'temperature.npy'
        if not temp_path.exists():
            return None, None, None, None, False, "temperature.npy not found"
        temperature = np.load(temp_path)  # (H, W)
        
        # 加载坐标
        coord_x_path = sample_dir / 'coord_x.npy'
        coord_y_path = sample_dir / 'coord_y.npy'
        if not coord_x_path.exists() or not coord_y_path.exists():
            return None, None, None, None, False, "coord files not found"
        coord_x = np.load(coord_x_path)  # (H, W)
        coord_y = np.load(coord_y_path)  # (H, W)
        
        # 加载PMSDF
        pmsdf_path = sample_dir / 'pmsdf.npy'
        if not pmsdf_path.exists():
            return None, None, None, None, False, "pmsdf.npy not found"
        pmsdf = np.load(pmsdf_path)  # (H, W, k)
        
        # 加载样本定义获取边界温度
        sample_def_path = sample_dir / 'sample_definition.json'
        boundary_temp = 273.15  # 默认值
        if sample_def_path.exists():
            with open(sample_def_path, 'r') as f:
                sample_def = json.load(f)
                boundary_temp = sample_def.get('solver_config', {}).get('boundary_temperature', 273.15)
        
        # 构建G_data
        H, W = temperature.shape
        
        # 确保cooling_sdf是3D的 (H, W, m)
        if cooling_sdf.ndim == 2:
            cooling_sdf = cooling_sdf[:, :, np.newaxis]
        
        m = cooling_sdf.shape[2]  # 冷却通道数
        
        # 创建cooling_temp通道（全场均匀）
        cooling_temp = np.full((H, W), boundary_temp, dtype=np.float32)
        
        # 组合G_data: (H, W, m + 3)
        G_data = np.zeros((H, W, m + 3), dtype=np.float32)
        G_data[:, :, :m] = cooling_sdf
        G_data[:, :, m] = cooling_temp
        G_data[:, :, m + 1] = coord_x
        G_data[:, :, m + 2] = coord_y
        
        # U_data
        U_data = pmsdf.astype(np.float32)
        if U_data.ndim == 2:
            U_data = U_data[:, :, np.newaxis]
        
        # T_data
        T_data = temperature[:, :, np.newaxis].astype(np.float32)
        
        return G_data, U_data, T_data, boundary_temp, True, ""
        
    except Exception as e:
        return None, None, None, None, False, str(e)


def package_dataset(
    source_dir: Path,
    output_path: Path,
    num_cooling_channels: int = 2,
    dataset_name: str = "heat_dataset_mc"
) -> Dict[str, Any]:
    """
    打包单个数据集
    
    Args:
        source_dir: 源数据目录 (包含samples子目录)
        output_path: 输出H5文件路径
        num_cooling_channels: 冷却通道数
        dataset_name: 数据集名称
    
    Returns:
        统计信息字典
    """
    samples_dir = source_dir / 'samples'
    if not samples_dir.exists():
        logger.error(f"samples目录不存在: {samples_dir}")
        return {"success": False, "error": "samples目录不存在"}
    
    sample_ids = get_sample_ids(samples_dir)
    if not sample_ids:
        logger.error(f"未找到样本: {samples_dir}")
        return {"success": False, "error": "未找到样本"}
    
    logger.info(f"找到 {len(sample_ids)} 个样本")
    
    # 先加载第一个样本获取维度信息
    first_sample_dir = samples_dir / f'sample_{sample_ids[0]:04d}'
    G_data, U_data, T_data, boundary_temp, success, error_msg = load_sample_data(
        first_sample_dir, num_cooling_channels
    )
    
    if not success:
        logger.error(f"加载第一个样本失败: {error_msg}")
        return {"success": False, "error": f"加载第一个样本失败: {error_msg}"}
    
    H, W, G_channels = G_data.shape
    U_channels = U_data.shape[2] if U_data.ndim == 3 else 1
    N = len(sample_ids)
    
    logger.info(f"数据维度: N={N}, H={H}, W={W}, G_channels={G_channels}, U_channels={U_channels}")
    
    # 创建H5文件
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    success_count = 0
    failed_samples = []
    
    with h5py.File(output_path, 'w') as f:
        # 创建数据集
        G_dset = f.create_dataset('G', shape=(N, H, W, G_channels), dtype=np.float32)
        U_dset = f.create_dataset('U', shape=(N, H, W, U_channels), dtype=np.float32)
        T_dset = f.create_dataset('T', shape=(N, H, W, 1), dtype=np.float32)
        
        # 存储第一个样本
        G_dset[0] = G_data
        U_dset[0] = U_data
        T_dset[0] = T_data
        success_count += 1
        
        # 处理剩余样本
        for idx, sid in enumerate(tqdm(sample_ids, desc="打包样本")):
            if idx == 0:
                continue  # 跳过第一个（已处理）
            
            sample_dir = samples_dir / f'sample_{sid:04d}'
            G_data, U_data, T_data, _, success, error_msg = load_sample_data(
                sample_dir, num_cooling_channels
            )
            
            if success:
                G_dset[idx] = G_data
                U_dset[idx] = U_data
                T_dset[idx] = T_data
                success_count += 1
            else:
                failed_samples.append((sid, error_msg))
                logger.warning(f"样本 {sid} 加载失败: {error_msg}")
        
        # 添加属性
        f.attrs['dataset_name'] = dataset_name
        f.attrs['total_samples'] = N
        f.attrs['success_samples'] = success_count
        f.attrs['grid_size'] = json.dumps([H, W])
        f.attrs['cooling_channels'] = num_cooling_channels
        f.attrs['G_channels'] = G_channels
        f.attrs['U_channels'] = U_channels
        f.attrs['G_channel_names'] = json.dumps(
            [f'cooling_sdf_{i}' for i in range(m)] + ['cooling_temp', 'coord_x', 'coord_y']
            if 'm' in dir() else ['cooling_sdf', 'cooling_temp', 'coord_x', 'coord_y']
        )
    
    result = {
        "success": True,
        "total_samples": N,
        "success_samples": success_count,
        "failed_samples": len(failed_samples),
        "failed_details": failed_samples[:10],  # 只记录前10个
        "output_file": str(output_path)
    }
    
    logger.info(f"打包完成: {success_count}/{N} 样本成功")
    return result


def batch_package(
    input_dir: Path,
    output_dir: Path,
    num_cooling_channels: int = 2,
    start_from: int = 1,
    end_at: int = 25
) -> Dict[str, Any]:
    """
    批量打包多个数据集
    
    Args:
        input_dir: 输入根目录 (包含 heat_dataset_source_* 子目录)
        output_dir: 输出目录
        num_cooling_channels: 冷却通道数
        start_from: 起始数据集编号
        end_at: 结束数据集编号
    
    Returns:
        汇总统计
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    for i in range(start_from, end_at + 1):
        source_name = f'heat_dataset_source_{i}'
        source_dir = input_dir / source_name
        
        if not source_dir.exists():
            logger.warning(f"数据集不存在: {source_dir}")
            continue
        
        output_name = f'{source_name}_mc.h5'
        output_path = output_dir / output_name
        
        logger.info(f"\n{'='*60}")
        logger.info(f"处理数据集 {i}/{end_at}: {source_name}")
        logger.info(f"{'='*60}")
        
        result = package_dataset(
            source_dir=source_dir,
            output_path=output_path,
            num_cooling_channels=num_cooling_channels,
            dataset_name=f'{source_name}_mc'
        )
        results[source_name] = result
    
    # 汇总
    total_success = sum(1 for r in results.values() if r.get('success', False))
    total_samples = sum(r.get('success_samples', 0) for r in results.values())
    
    summary = {
        "total_datasets": len(results),
        "successful_datasets": total_success,
        "total_samples_packaged": total_samples,
        "details": results
    }
    
    logger.info(f"\n{'='*60}")
    logger.info(f"批量打包完成: {total_success}/{len(results)} 数据集成功")
    logger.info(f"总样本数: {total_samples}")
    logger.info(f"{'='*60}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description='多通道散热SDF数据集打包')
    parser.add_argument('--input-dir', type=str, required=True, help='输入根目录')
    parser.add_argument('--output-dir', type=str, required=True, help='输出目录')
    parser.add_argument('--num-cooling-channels', type=int, default=2, help='冷却通道数')
    parser.add_argument('--start-from', type=int, default=1, help='起始数据集编号')
    parser.add_argument('--end-at', type=int, default=25, help='结束数据集编号')
    parser.add_argument('--single', type=str, default=None, help='单独处理指定数据集编号')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if args.single:
        # 单独处理一个数据集
        i = int(args.single)
        source_dir = input_dir / f'heat_dataset_source_{i}'
        output_path = output_dir / f'heat_dataset_source_{i}_mc.h5'
        
        result = package_dataset(
            source_dir=source_dir,
            output_path=output_path,
            num_cooling_channels=args.num_cooling_channels
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        # 批量处理
        result = batch_package(
            input_dir=input_dir,
            output_dir=output_dir,
            num_cooling_channels=args.num_cooling_channels,
            start_from=args.start_from,
            end_at=args.end_at
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
