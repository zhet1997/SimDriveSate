"""
数据生成器单元测试
"""

import unittest
import tempfile
import shutil
import os
import sys
from pathlib import Path

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from simdrivesate.data_generation import (
    DataGenerator, DataGenerationConfig, GenerationStage,
    ComponentConfig, DomainConfig, CoolingConfig, SolverConfig
)


class TestDataGenerationConfig(unittest.TestCase):
    """测试数据生成配置"""
    
    def test_default_config(self):
        """测试默认配置"""
        config = DataGenerationConfig()
        
        self.assertEqual(config.num_samples, 100)
        self.assertEqual(config.output_dir, "./data_samples")
        self.assertIsNone(config.num_processes)
        self.assertEqual(config.max_processes, 16)
        self.assertIn(GenerationStage.LAYOUT, config.enabled_stages)
        self.assertIn(GenerationStage.TEMPERATURE, config.enabled_stages)
        self.assertIn(GenerationStage.POSTPROCESS, config.enabled_stages)
    
    def test_custom_config(self):
        """测试自定义配置"""
        config = DataGenerationConfig(
            num_samples=50,
            output_dir="./test_output",
            num_processes=4,
            enabled_stages=[GenerationStage.LAYOUT]
        )
        
        self.assertEqual(config.num_samples, 50)
        self.assertEqual(config.output_dir, "./test_output")
        self.assertEqual(config.num_processes, 4)
        self.assertEqual(len(config.enabled_stages), 1)
        self.assertIn(GenerationStage.LAYOUT, config.enabled_stages)
    
    def test_config_serialization(self):
        """测试配置序列化"""
        config = DataGenerationConfig(
            num_samples=10,
            output_dir="./test_serialization"
        )
        
        # 测试转换为字典
        config_dict = config.to_dict()
        self.assertIn("num_samples", config_dict)
        self.assertIn("component", config_dict)
        self.assertIn("domain", config_dict)
        
        # 测试从字典创建
        new_config = DataGenerationConfig.from_dict(config_dict)
        self.assertEqual(new_config.num_samples, config.num_samples)
        self.assertEqual(new_config.output_dir, config.output_dir)
    
    def test_config_json(self):
        """测试配置JSON序列化"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_file = Path(temp_dir) / "test_config.json"
            
            config = DataGenerationConfig(
                num_samples=5,
                output_dir="./test_json"
            )
            
            # 保存到JSON
            config.to_json(str(config_file))
            self.assertTrue(config_file.exists())
            
            # 从JSON加载
            loaded_config = DataGenerationConfig.from_json(str(config_file))
            self.assertEqual(loaded_config.num_samples, config.num_samples)
            self.assertEqual(loaded_config.output_dir, config.output_dir)


class TestDataGenerator(unittest.TestCase):
    """测试数据生成器"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.config = DataGenerationConfig(
            num_samples=3,
            output_dir=self.temp_dir,
            num_processes=1,  # 单进程便于测试
            enabled_stages=[GenerationStage.LAYOUT, GenerationStage.TEMPERATURE, GenerationStage.POSTPROCESS]
        )
        
        # 简化配置以提高测试速度
        self.config.component.num_components_range = (1, 2)
        self.config.component.max_sampling_attempts = 10
        self.config.solver.mesh_size = (16, 16)  # 小网格
        self.config.cooling.max_attempts = 10
    
    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_generator_initialization(self):
        """测试生成器初始化"""
        generator = DataGenerator(self.config)
        
        self.assertEqual(generator.config, self.config)
        self.assertTrue(Path(generator.output_dir).exists())
        self.assertTrue(Path(generator.layout_dir).exists())
        self.assertTrue(Path(generator.temperature_dir).exists())
        self.assertTrue(Path(generator.final_dir).exists())
    
    def test_generate_components(self):
        """测试元件生成"""
        generator = DataGenerator(self.config)
        
        components = generator._generate_components(0)
        
        self.assertIsInstance(components, list)
        self.assertGreater(len(components), 0)
        self.assertLessEqual(len(components), self.config.component.num_components_range[1])
        
        for comp in components:
            self.assertIn("id", comp)
            self.assertIn("shape", comp)
            self.assertIn("power", comp)
            self.assertIn(comp["shape"], self.config.component.shapes)
    
    def test_calculate_layout_domain(self):
        """测试布局域计算"""
        generator = DataGenerator(self.config)
        
        # 创建测试元件
        components = [
            {"shape": "rect", "width": 0.01, "height": 0.01},
            {"shape": "circle", "radius": 0.005}
        ]
        
        domain = generator._calculate_layout_domain(components)
        
        self.assertIsInstance(domain, tuple)
        self.assertEqual(len(domain), 2)
        self.assertGreater(domain[0], 0)
        self.assertGreater(domain[1], 0)
        self.assertEqual(domain[0], domain[1])  # 正方形域
    
    def test_generate_cooling_lines(self):
        """测试散热线生成"""
        generator = DataGenerator(self.config)
        
        layout_domain = (0.1, 0.1)
        cooling_lines = generator._generate_cooling_lines(layout_domain)
        
        self.assertIsInstance(cooling_lines, list)
        self.assertLessEqual(len(cooling_lines), self.config.cooling.max_lines)
        
        for line in cooling_lines:
            self.assertIn("edge", line)
            self.assertIn("endpoints", line)
            self.assertIn("length", line)
            self.assertIn(line["edge"], self.config.cooling.edges)
            self.assertEqual(len(line["endpoints"]), 2)
    
    def test_check_line_overlap(self):
        """测试散热线重叠检查"""
        generator = DataGenerator(self.config)
        
        # 测试不重叠的线
        line1 = {"endpoints": [(0.0, 0.0), (0.1, 0.0)]}
        line2 = {"endpoints": [(0.0, 0.1), (0.1, 0.1)]}
        
        self.assertFalse(generator._check_line_overlap(line1, [line2]))
        
        # 测试重叠的线
        line3 = {"endpoints": [(0.0, 0.0), (0.1, 0.0)]}
        line4 = {"endpoints": [(0.05, 0.0), (0.15, 0.0)]}
        
        self.assertTrue(generator._check_line_overlap(line3, [line4]))
    
    def test_get_num_processes(self):
        """测试进程数计算"""
        generator = DataGenerator(self.config)
        
        # 测试指定进程数
        self.config.num_processes = 4
        self.assertEqual(generator._get_num_processes(), 4)
        
        # 测试自动检测
        self.config.num_processes = None
        processes = generator._get_num_processes()
        self.assertGreater(processes, 0)
        self.assertLessEqual(processes, self.config.max_processes)


class TestDataGeneratorIntegration(unittest.TestCase):
    """集成测试"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.config = DataGenerationConfig(
            num_samples=2,
            output_dir=self.temp_dir,
            num_processes=1,
            enabled_stages=[GenerationStage.LAYOUT]  # 只测试布局生成
        )
        
        # 简化配置
        self.config.component.num_components_range = (1, 1)
        self.config.component.max_sampling_attempts = 5
        self.config.solver.mesh_size = (8, 8)
        self.config.cooling.max_attempts = 5
    
    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_layout_generation_only(self):
        """测试仅布局生成"""
        generator = DataGenerator(self.config)
        
        # 生成布局
        results = generator.generate_layouts()
        
        self.assertEqual(len(results), self.config.num_samples)
        
        # 检查结果
        for result in results:
            self.assertIsInstance(result.success, bool)
            self.assertIsInstance(result.message, str)
            self.assertIsInstance(result.sample_id, int)
        
        # 检查文件是否生成
        layout_files = list(Path(self.temp_dir).glob("layouts/layout_*.json"))
        self.assertGreater(len(layout_files), 0)


if __name__ == "__main__":
    unittest.main()
