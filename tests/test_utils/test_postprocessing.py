"""
测试后处理模块
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import json

from simdrivesate.utils.postprocessing import (
    convert_cooling_mask_to_sdf,
    generate_coordinate_grids,
    preprocess_sample_data,
    validate_sample_files,
    validate_sample_data
)


class TestCoolingSDF:
    """测试cooling_sdf转换"""
    
    def test_convert_cooling_mask_to_sdf_basic(self):
        """测试基本SDF转换"""
        # 创建简单的冷却掩模
        cooling_mask = np.zeros((256, 256), dtype=np.float32)
        cooling_mask[100:150, 100:150] = 1.0  # 中心区域
        
        domain_size = (1.0, 1.0)  # 1m x 1m
        
        cooling_sdf = convert_cooling_mask_to_sdf(cooling_mask, domain_size)
        
        # 验证形状
        assert cooling_sdf.shape == (256, 256)
        assert cooling_sdf.dtype == np.float32
        
        # 验证内部为负值，外部为正值
        assert cooling_sdf[125, 125] < 0  # 中心点应为负值
        assert cooling_sdf[0, 0] > 0      # 角点应为正值
    
    def test_convert_cooling_mask_to_sdf_edge(self):
        """测试边界上的SDF值"""
        cooling_mask = np.zeros((256, 256), dtype=np.float32)
        cooling_mask[:, 0] = 1.0  # 左边缘
        
        domain_size = (1.0, 1.0)
        cooling_sdf = convert_cooling_mask_to_sdf(cooling_mask, domain_size)
        
        # 边界处应接近0
        assert np.abs(cooling_sdf[128, 1]) < 0.01


class TestCoordinateGrids:
    """测试坐标网格生成"""
    
    def test_generate_coordinate_grids_center(self):
        """测试中心原点坐标网格"""
        domain_size = (1.0, 1.0)
        grid_size = (256, 256)
        
        coord_x, coord_y = generate_coordinate_grids(
            domain_size, grid_size, origin="center"
        )
        
        # 验证形状
        assert coord_x.shape == (256, 256)
        assert coord_y.shape == (256, 256)
        assert coord_x.dtype == np.float32
        assert coord_y.dtype == np.float32
        
        # 验证中心点接近(0, 0)
        center_idx = 127  # 对于256网格
        assert np.abs(coord_x[center_idx, center_idx]) < 0.01
        assert np.abs(coord_y[center_idx, center_idx]) < 0.01
        
        # 验证范围
        assert coord_x.min() < 0 and coord_x.max() > 0
        assert coord_y.min() < 0 and coord_y.max() > 0
    
    def test_generate_coordinate_grids_corner(self):
        """测试角点原点坐标网格"""
        domain_size = (1.0, 1.0)
        grid_size = (256, 256)
        
        coord_x, coord_y = generate_coordinate_grids(
            domain_size, grid_size, origin="corner"
        )
        
        # 验证左下角接近(0, 0)
        assert np.abs(coord_x[0, 0]) < 0.01
        assert np.abs(coord_y[0, 0]) < 0.01
        
        # 验证范围
        assert coord_x.min() >= 0
        assert coord_y.min() >= 0


class TestSampleValidation:
    """测试样本验证"""
    
    def test_validate_sample_files_success(self, tmp_path):
        """测试文件验证成功"""
        # 创建必需文件
        sample_dir = tmp_path / "sample_0001"
        sample_dir.mkdir()
        
        # 创建必需文件
        (sample_dir / "sample_info.json").write_text("{}")
        np.save(sample_dir / "temperature.npy", np.zeros((256, 256)))
        np.save(sample_dir / "heat_source.npy", np.zeros((256, 256)))
        
        is_valid, message = validate_sample_files(sample_dir)
        
        assert is_valid
        assert "完整" in message
    
    def test_validate_sample_files_missing(self, tmp_path):
        """测试缺少文件"""
        sample_dir = tmp_path / "sample_0001"
        sample_dir.mkdir()
        
        # 仅创建部分文件
        (sample_dir / "sample_info.json").write_text("{}")
        
        is_valid, message = validate_sample_files(sample_dir)
        
        assert not is_valid
        assert "缺少" in message
    
    def test_validate_sample_data_success(self, tmp_path):
        """测试数据验证成功"""
        sample_dir = tmp_path / "sample_0001"
        sample_dir.mkdir()
        
        # 创建有效数据
        sample_info = {
            "layout_domain": [1.0, 1.0],
            "boundary_temperature": 300.0
        }
        (sample_dir / "sample_info.json").write_text(json.dumps(sample_info))
        
        temperature = np.random.uniform(273, 350, (256, 256))
        np.save(sample_dir / "temperature.npy", temperature)
        
        heat_source = np.random.uniform(0, 1000, (256, 256))
        np.save(sample_dir / "heat_source.npy", heat_source)
        
        is_valid, message = validate_sample_data(sample_dir, check_ranges=True)
        
        assert is_valid
        assert "通过" in message
    
    def test_validate_sample_data_temperature_too_high(self, tmp_path):
        """测试温度过高"""
        sample_dir = tmp_path / "sample_0001"
        sample_dir.mkdir()
        
        sample_info = {
            "layout_domain": [1.0, 1.0],
            "boundary_temperature": 300.0
        }
        (sample_dir / "sample_info.json").write_text(json.dumps(sample_info))
        
        # 温度过高
        temperature = np.random.uniform(400, 500, (256, 256))
        np.save(sample_dir / "temperature.npy", temperature)
        
        heat_source = np.zeros((256, 256))
        np.save(sample_dir / "heat_source.npy", heat_source)
        
        is_valid, message = validate_sample_data(sample_dir, check_ranges=True)
        
        assert not is_valid
        assert "超过" in message or "temperature" in message.lower()


class TestPreprocessing:
    """测试预处理功能"""
    
    def test_preprocess_sample_data_coords_only(self, tmp_path):
        """测试仅生成坐标网格"""
        sample_dir = tmp_path / "sample_0001"
        sample_dir.mkdir()
        
        # 创建配置文件
        sample_info = {
            "layout_domain": [1.0, 1.0],
            "boundary_temperature": 300.0
        }
        (sample_dir / "sample_info.json").write_text(json.dumps(sample_info))
        
        success, message, data = preprocess_sample_data(
            sample_dir,
            generate_sdf=False,
            generate_coords=True
        )
        
        assert success
        assert (sample_dir / "coord_x.npy").exists()
        assert (sample_dir / "coord_y.npy").exists()
        assert "coord_x" in data
        assert "coord_y" in data
    
    def test_preprocess_sample_data_missing_config(self, tmp_path):
        """测试缺少配置文件"""
        sample_dir = tmp_path / "sample_0001"
        sample_dir.mkdir()
        
        success, message, data = preprocess_sample_data(sample_dir)
        
        assert not success
        assert "不存在" in message or "json" in message.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

