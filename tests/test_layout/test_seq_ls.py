"""
SeqLS布局算法单元测试
"""

import sys
import os
import unittest
import json
import tempfile

# 添加项目路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from simdrivesate.layout import SeqLS, LayoutConfig, LayoutResult


class TestSeqLS(unittest.TestCase):
    """SeqLS布局算法测试类"""
    
    def setUp(self):
        """测试前准备"""
        self.config = LayoutConfig(
            layout_domain=(0.1, 0.1),
            mesh_size=(256, 256),
            tolerance=1e-8,
            max_sampling_attempts=500
        )
        self.seq_ls = SeqLS(self.config)
    
    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.seq_ls.layout_width, 0.1)
        self.assertEqual(self.seq_ls.layout_height, 0.1)
        self.assertEqual(self.seq_ls.mesh_N, 256)
        self.assertEqual(self.seq_ls.mesh_M, 256)
    
    def test_rect_layout(self):
        """测试矩形布局"""
        components = [
            {"id": 0, "shape": "rect", "width": 0.024, "height": 0.024, "power": 6000, "total_power": 3.5, "area": 0.000576},
            {"id": 1, "shape": "rect", "width": 0.02, "height": 0.02, "power": 5000, "total_power": 2.0, "area": 0.0004}
        ]
        
        result = self.seq_ls.layout(components)
        
        self.assertTrue(result.success)
        self.assertEqual(result.placed_components, 2)
        self.assertEqual(len(result.components), 2)
        
        # 验证元件有中心坐标
        for comp in result.components:
            self.assertIsNotNone(comp.center)
            self.assertIsInstance(comp.center, tuple)
            self.assertEqual(len(comp.center), 2)
    
    def test_circle_layout(self):
        """测试圆形布局"""
        components = [
            {"id": 0, "shape": "circle", "radius": 0.012, "power": 5000, "total_power": 2.3, "area": 0.000452},
            {"id": 1, "shape": "circle", "radius": 0.01, "power": 4000, "total_power": 1.3, "area": 0.000314}
        ]
        
        result = self.seq_ls.layout(components)
        
        self.assertTrue(result.success)
        self.assertEqual(result.placed_components, 2)
    
    def test_capsule_horizontal_layout(self):
        """测试横向胶囊布局"""
        components = [
            {
                "id": 0,
                "shape": "capsule",
                "length": 0.048,
                "width": 0.012,
                "rotation": 0,
                "power": 8000,
                "total_power": 4.6,
                "area": 0.000576
            }
        ]
        
        result = self.seq_ls.layout(components)
        
        self.assertTrue(result.success)
        self.assertEqual(result.placed_components, 1)
        self.assertEqual(result.components[0].rotation, 0)
    
    def test_capsule_vertical_layout(self):
        """测试纵向胶囊布局"""
        components = [
            {
                "id": 0,
                "shape": "capsule",
                "length": 0.048,
                "width": 0.012,
                "rotation": 90,
                "power": 8000,
                "total_power": 4.6,
                "area": 0.000576
            }
        ]
        
        result = self.seq_ls.layout(components)
        
        self.assertTrue(result.success)
        self.assertEqual(result.placed_components, 1)
        self.assertEqual(result.components[0].rotation, 90)
    
    def test_mixed_shapes_layout(self):
        """测试混合形状布局"""
        components = [
            {"id": 0, "shape": "rect", "width": 0.02, "height": 0.02, "power": 6000, "total_power": 2.4, "area": 0.0004},
            {"id": 1, "shape": "circle", "radius": 0.01, "power": 5000, "total_power": 1.6, "area": 0.000314},
            {"id": 2, "shape": "capsule", "length": 0.03, "width": 0.008, "rotation": 0, "power": 7000, "total_power": 1.7, "area": 0.00024}
        ]
        
        result = self.seq_ls.layout(components)
        
        self.assertTrue(result.success)
        self.assertEqual(result.placed_components, 3)
    
    def test_invalid_component_size(self):
        """测试无效元件尺寸"""
        # 元件太小，小于网格尺寸
        components = [
            {"id": 0, "shape": "rect", "width": 0.0001, "height": 0.0001, "power": 1000, "total_power": 0.01, "area": 0.00000001}
        ]
        
        result = self.seq_ls.layout(components)
        
        self.assertFalse(result.success)
        self.assertEqual(result.placed_components, 0)
    
    def test_layout_capacity(self):
        """测试布局容量限制"""
        # 尝试放置过多元件
        components = []
        for i in range(20):
            components.append({
                "id": i,
                "shape": "rect",
                "width": 0.02,
                "height": 0.02,
                "power": 5000,
                "total_power": 2.0,
                "area": 0.0004
            })
        
        result = self.seq_ls.layout(components)
        
        # 可能无法放置所有元件
        self.assertGreater(result.placed_components, 0)
        self.assertLessEqual(result.placed_components, len(components))
    
    def test_json_interface(self):
        """测试JSON接口"""
        components = [
            {"id": 0, "shape": "rect", "width": 0.024, "height": 0.024, "power": 6000, "total_power": 3.5, "area": 0.000576}
        ]
        
        # 创建临时文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(components, f)
            comp_json_path = f.name
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            output_json_path = f.name
        
        try:
            # 测试从JSON读取并输出到JSON
            self.seq_ls.layout_to_json(components, output_json_path)
            
            # 验证输出文件存在
            self.assertTrue(os.path.exists(output_json_path))
            
            # 读取并验证内容
            result = LayoutResult.from_json(output_json_path)
            self.assertTrue(result.success)
            self.assertEqual(len(result.components), 1)
            
        finally:
            # 清理临时文件
            if os.path.exists(comp_json_path):
                os.unlink(comp_json_path)
            if os.path.exists(output_json_path):
                os.unlink(output_json_path)
    
    def test_config_to_json(self):
        """测试配置保存和加载"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            config_path = f.name
        
        try:
            # 保存配置
            self.config.to_json(config_path)
            
            # 加载配置
            loaded_config = LayoutConfig.from_json(config_path)
            
            # 验证
            self.assertEqual(loaded_config.layout_domain, self.config.layout_domain)
            self.assertEqual(loaded_config.mesh_size, self.config.mesh_size)
            self.assertEqual(loaded_config.tolerance, self.config.tolerance)
            
        finally:
            if os.path.exists(config_path):
                os.unlink(config_path)
    
    def test_no_overlap(self):
        """测试元件无重叠"""
        components = [
            {"id": 0, "shape": "rect", "width": 0.02, "height": 0.02, "power": 6000, "total_power": 2.4, "area": 0.0004},
            {"id": 1, "shape": "rect", "width": 0.02, "height": 0.02, "power": 6000, "total_power": 2.4, "area": 0.0004},
            {"id": 2, "shape": "circle", "radius": 0.01, "power": 5000, "total_power": 1.6, "area": 0.000314}
        ]
        
        result = self.seq_ls.layout(components)
        
        # 验证所有元件都成功放置
        if result.success:
            # 简单验证：所有元件中心坐标不同
            centers = [comp.center for comp in result.components]
            self.assertEqual(len(centers), len(set(centers)))


def run_tests():
    """运行所有测试"""
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSeqLS)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)

