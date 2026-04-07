"""
测试数据集打包模块
"""

import pytest
import numpy as np
from pathlib import Path
import json
import h5py

from simdrivesate.utils.dataset_packaging import (
    get_existing_sample_ids,
    analyze_boundary_temperatures,
    process_single_sample_for_ml,
    collect_and_package_dataset,
    load_h5_dataset
)


class TestSampleScanning:
    """测试样本扫描功能"""
    
    def test_get_existing_sample_ids_basic(self, tmp_path):
        """测试基本样本ID扫描"""
        # 创建测试样本目录
        for i in [1, 5, 10, 100]:
            (tmp_path / f"sample_{i:04d}").mkdir()
        
        # 创建一些非样本目录
        (tmp_path / "other_dir").mkdir()
        (tmp_path / "sample_invalid").mkdir()
        
        sample_ids = get_existing_sample_ids(tmp_path)
        
        assert sample_ids == [1, 5, 10, 100]
    
    def test_get_existing_sample_ids_empty(self, tmp_path):
        """测试空目录"""
        sample_ids = get_existing_sample_ids(tmp_path)
        assert sample_ids == []
    
    def test_get_existing_sample_ids_duplicates(self, tmp_path):
        """测试重复ID处理"""
        # 创建相同ID的目录（虽然不太可能）
        (tmp_path / "sample_0001").mkdir()
        
        sample_ids = get_existing_sample_ids(tmp_path)
        
        # 应该去重
        assert len(sample_ids) == len(set(sample_ids))


class TestTemperatureAnalysis:
    """测试温度分析功能"""
    
    def test_analyze_boundary_temperatures(self, tmp_path):
        """测试边界温度分析"""
        # 创建测试样本
        temps = [260.0, 270.0, 280.0, 290.0]
        
        for i, temp in enumerate(temps):
            sample_dir = tmp_path / f"sample_{i:04d}"
            sample_dir.mkdir()
            
            sample_info = {
                "boundary_temperature": temp,
                "layout_domain": [1.0, 1.0]
            }
            (sample_dir / "sample_info.json").write_text(json.dumps(sample_info))
        
        temperatures, valid_samples = analyze_boundary_temperatures(
            tmp_path, sample_ids=[0, 1, 2, 3]
        )
        
        assert len(temperatures) == 4
        assert len(valid_samples) == 4
        assert np.allclose(temperatures, temps)
        assert temperatures.mean() == pytest.approx(275.0)
    
    def test_analyze_boundary_temperatures_missing_file(self, tmp_path):
        """测试缺少配置文件的情况"""
        # 创建样本目录但不创建配置文件
        (tmp_path / "sample_0001").mkdir()
        
        temperatures, valid_samples = analyze_boundary_temperatures(
            tmp_path, sample_ids=[1]
        )
        
        # 应该跳过无效样本
        assert len(temperatures) == 0
        assert len(valid_samples) == 0


class TestMLDataProcessing:
    """测试机器学习数据处理"""
    
    def create_test_sample(self, sample_dir: Path, boundary_temp: float = 300.0):
        """创建测试样本数据"""
        sample_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建配置
        sample_info = {
            "boundary_temperature": boundary_temp,
            "layout_domain": [1.0, 1.0]
        }
        (sample_dir / "sample_info.json").write_text(json.dumps(sample_info))
        
        # 创建数据文件
        np.save(sample_dir / "sdf.npy", np.random.randn(256, 256).astype(np.float32))
        np.save(sample_dir / "heat_source.npy", np.random.uniform(0, 1000, (256, 256)).astype(np.float32))
        np.save(sample_dir / "cooling_sdf.npy", np.random.randn(256, 256).astype(np.float32))
        np.save(sample_dir / "coord_x.npy", np.random.randn(256, 256).astype(np.float32))
        np.save(sample_dir / "coord_y.npy", np.random.randn(256, 256).astype(np.float32))
        np.save(sample_dir / "temperature.npy", np.random.uniform(273, 350, (256, 256)).astype(np.float32))
    
    def test_process_single_sample_for_ml_default(self, tmp_path):
        """测试默认通道处理"""
        sample_dir = tmp_path / "sample_0001"
        self.create_test_sample(sample_dir)
        
        inputs, outputs, success, message = process_single_sample_for_ml(sample_dir)
        
        assert success
        assert inputs.shape == (256, 256, 6)  # 默认6个输入通道
        assert outputs.shape == (256, 256, 1)  # 1个输出通道
        assert inputs.dtype == np.float32
        assert outputs.dtype == np.float32
    
    def test_process_single_sample_for_ml_uniform_cooling(self, tmp_path):
        """测试统一cooling_temp策略"""
        sample_dir = tmp_path / "sample_0001"
        boundary_temp = 285.0
        self.create_test_sample(sample_dir, boundary_temp)
        
        inputs, outputs, success, message = process_single_sample_for_ml(
            sample_dir,
            use_uniform_cooling_temp=True
        )
        
        assert success
        # cooling_temp通道（索引3）应该全是boundary_temp
        cooling_temp_channel = inputs[:, :, 3]
        assert np.all(cooling_temp_channel == boundary_temp)
    
    def test_process_single_sample_for_ml_custom_channels(self, tmp_path):
        """测试自定义通道"""
        sample_dir = tmp_path / "sample_0001"
        self.create_test_sample(sample_dir)
        
        input_channels = ['component_power', 'coord_x', 'coord_y']
        
        inputs, outputs, success, message = process_single_sample_for_ml(
            sample_dir,
            input_channels=input_channels
        )
        
        assert success
        assert inputs.shape == (256, 256, 3)  # 3个自定义通道
    
    def test_process_single_sample_for_ml_missing_file(self, tmp_path):
        """测试缺少文件"""
        sample_dir = tmp_path / "sample_0001"
        sample_dir.mkdir()
        
        # 仅创建配置文件
        sample_info = {"boundary_temperature": 300.0, "layout_domain": [1.0, 1.0]}
        (sample_dir / "sample_info.json").write_text(json.dumps(sample_info))
        
        inputs, outputs, success, message = process_single_sample_for_ml(sample_dir)
        
        assert not success
        assert inputs is None
        assert outputs is None
        assert "不存在" in message or "exist" in message.lower()


class TestDatasetPackaging:
    """测试数据集打包"""
    
    def create_test_dataset(self, root_dir: Path, num_samples: int = 5):
        """创建测试数据集"""
        for i in range(num_samples):
            sample_dir = root_dir / f"sample_{i:04d}"
            sample_dir.mkdir(parents=True)
            
            # 创建配置
            sample_info = {
                "boundary_temperature": 260.0 + i * 5,
                "layout_domain": [1.0, 1.0]
            }
            (sample_dir / "sample_info.json").write_text(json.dumps(sample_info))
            
            # 创建数据
            np.save(sample_dir / "sdf.npy", np.random.randn(256, 256).astype(np.float32))
            np.save(sample_dir / "heat_source.npy", np.random.uniform(0, 1000, (256, 256)).astype(np.float32))
            np.save(sample_dir / "cooling_sdf.npy", np.random.randn(256, 256).astype(np.float32))
            np.save(sample_dir / "coord_x.npy", np.random.randn(256, 256).astype(np.float32))
            np.save(sample_dir / "coord_y.npy", np.random.randn(256, 256).astype(np.float32))
            np.save(sample_dir / "temperature.npy", np.random.uniform(273, 350, (256, 256)).astype(np.float32))
    
    def test_collect_and_package_dataset_h5_only(self, tmp_path):
        """测试仅保存H5格式"""
        root_dir = tmp_path / "samples"
        output_dir = tmp_path / "output"
        
        self.create_test_dataset(root_dir, num_samples=3)
        
        stats = collect_and_package_dataset(
            root_dir=root_dir,
            output_dir=output_dir,
            dataset_name="test_dataset",
            validate_samples=False,
            save_h5=True,
            save_mat=False
        )
        
        assert stats['successful_saves'] == 3
        assert (output_dir / "test_dataset.h5").exists()
        assert not (output_dir / "test_dataset.mat").exists()
    
    def test_collect_and_package_dataset_all_formats(self, tmp_path):
        """测试保存所有格式"""
        root_dir = tmp_path / "samples"
        output_dir = tmp_path / "output"
        
        self.create_test_dataset(root_dir, num_samples=2)
        
        stats = collect_and_package_dataset(
            root_dir=root_dir,
            output_dir=output_dir,
            dataset_name="test_dataset",
            validate_samples=False,
            save_h5=True,
            save_mat=True
        )
        
        assert stats['successful_saves'] == 2
        assert (output_dir / "test_dataset.h5").exists()
        assert (output_dir / "test_dataset.mat").exists()
    
    def test_load_h5_dataset(self, tmp_path):
        """测试加载H5数据集"""
        root_dir = tmp_path / "samples"
        output_dir = tmp_path / "output"
        
        self.create_test_dataset(root_dir, num_samples=3)
        
        # 先打包
        collect_and_package_dataset(
            root_dir=root_dir,
            output_dir=output_dir,
            dataset_name="test_dataset",
            validate_samples=False,
            save_h5=True,
            save_mat=False
        )
        
        # 再加载
        h5_file = output_dir / "test_dataset.h5"
        dataset = load_h5_dataset(h5_file, load_metadata=True)
        
        assert 'inputs' in dataset
        assert 'outputs' in dataset
        assert 'sample_ids' in dataset
        assert 'metadata' in dataset
        
        assert dataset['inputs'].shape[0] == 3  # 3个样本
        assert dataset['outputs'].shape[0] == 3
        assert len(dataset['sample_ids']) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


