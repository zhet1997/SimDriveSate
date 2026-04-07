"""
温度场求解器单元测试

测试求解器模块的各项功能
"""

import unittest
import numpy as np
import tempfile
import os
import sys

# 添加项目路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from simdrivesate.solver import (
    SolverConfig, SolverResult, HeatSource, BoundaryCondition,
    TemperatureFieldSolver, FenicsxSolver
)


class TestSolverInterfaces(unittest.TestCase):
    """测试求解器接口"""
    
    def test_solver_config_creation(self):
        """测试求解器配置创建"""
        config = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(64, 64),
            boundary_temperature=298.0,
            thermal_conductivity=1.0,
            tolerance=1e-8
        )
        
        self.assertEqual(config.layout_domain, (0.1, 0.08))
        self.assertEqual(config.mesh_size, (64, 64))
        self.assertEqual(config.boundary_temperature, 298.0)
        self.assertEqual(config.thermal_conductivity, 1.0)
        self.assertEqual(config.tolerance, 1e-8)
    
    def test_solver_config_json(self):
        """测试求解器配置JSON序列化"""
        config = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(64, 64),
            boundary_temperature=298.0,
            thermal_conductivity=1.0
        )
        
        # 测试字典转换
        config_dict = config.to_dict()
        self.assertEqual(config_dict["layout_domain"], [0.1, 0.08])
        self.assertEqual(config_dict["mesh_size"], [64, 64])
        
        # 测试从字典创建
        config_from_dict = SolverConfig.from_dict(config_dict)
        self.assertEqual(config_from_dict.layout_domain, (0.1, 0.08))
        self.assertEqual(config_from_dict.mesh_size, (64, 64))
        
        # 测试JSON文件操作
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            config.to_json(temp_path)
            config_from_json = SolverConfig.from_json(temp_path)
            self.assertEqual(config_from_json.layout_domain, config.layout_domain)
            self.assertEqual(config_from_json.mesh_size, config.mesh_size)
        finally:
            os.unlink(temp_path)
    
    def test_heat_source_creation(self):
        """测试热源创建"""
        # 矩形热源
        rect_source = HeatSource(
            id=0,
            shape="rect",
            center=(0.05, 0.04),
            power=1000.0,
            width=0.02,
            height=0.01
        )
        
        self.assertEqual(rect_source.shape, "rect")
        self.assertEqual(rect_source.center, (0.05, 0.04))
        self.assertEqual(rect_source.power, 1000.0)
        
        # 圆形热源
        circle_source = HeatSource(
            id=1,
            shape="circle",
            center=(0.03, 0.06),
            power=800.0,
            radius=0.005
        )
        
        self.assertEqual(circle_source.shape, "circle")
        self.assertEqual(circle_source.radius, 0.005)
        
        # 胶囊热源
        capsule_source = HeatSource(
            id=2,
            shape="capsule",
            center=(0.07, 0.02),
            power=1200.0,
            length=0.03,
            width=0.008,
            rotation=0
        )
        
        self.assertEqual(capsule_source.shape, "capsule")
        self.assertEqual(capsule_source.rotation, 0)
    
    def test_heat_source_json(self):
        """测试热源JSON序列化"""
        source = HeatSource(
            id=0,
            shape="rect",
            center=(0.05, 0.04),
            power=1000.0,
            width=0.02,
            height=0.01
        )
        
        source_dict = source.to_dict()
        self.assertEqual(source_dict["id"], 0)
        self.assertEqual(source_dict["shape"], "rect")
        self.assertEqual(source_dict["center"], [0.05, 0.04])
        
        source_from_dict = HeatSource.from_dict(source_dict)
        self.assertEqual(source_from_dict.id, source.id)
        self.assertEqual(source_from_dict.shape, source.shape)
        self.assertEqual(source_from_dict.center, source.center)
    
    def test_boundary_condition_creation(self):
        """测试边界条件创建"""
        bc = BoundaryCondition(
            endpoints=((0.0, 0.0), (0.1, 0.0)),
            temperature=298.0
        )
        
        self.assertEqual(bc.endpoints, ((0.0, 0.0), (0.1, 0.0)))
        self.assertEqual(bc.temperature, 298.0)
    
    def test_solver_result_creation(self):
        """测试求解结果创建"""
        # 创建测试数据
        temp_field = np.random.rand(64, 64) * 100 + 298
        source_matrix = np.random.rand(65, 65) * 1000
        
        result = SolverResult(
            success=True,
            temperature_field=temp_field,
            source_matrix=source_matrix,
            message="测试成功"
        )
        
        result.calculate_statistics()
        
        self.assertTrue(result.success)
        self.assertEqual(result.message, "测试成功")
        self.assertIsNotNone(result.max_temperature)
        self.assertIsNotNone(result.min_temperature)
        self.assertIsNotNone(result.average_temperature)


class TestFenicsxSolver(unittest.TestCase):
    """测试FEniCSx核心求解器"""
    
    def setUp(self):
        """测试前准备"""
        self.config = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(32, 32),  # 使用较小的网格以加快测试
            boundary_temperature=298.0,
            thermal_conductivity=1.0,
            tolerance=1e-8
        )
        self.solver = FenicsxSolver(self.config)
    
    def test_solver_initialization(self):
        """测试求解器初始化"""
        self.assertEqual(self.solver.config, self.config)
        self.assertIsNone(self.solver.temperature_field)
        self.assertIsNone(self.solver.function_space)
        self.assertIsNone(self.solver.source_matrix)
    
    def test_source_matrix_generation_rect(self):
        """测试矩形热源矩阵生成"""
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        source_matrix = self.solver._generate_source_matrix(heat_sources)
        
        self.assertEqual(source_matrix.shape, (33, 33))  # (ny+1, nx+1)
        self.assertGreater(np.sum(source_matrix), 0)  # 应该有非零值
    
    def test_source_matrix_generation_circle(self):
        """测试圆形热源矩阵生成"""
        heat_sources = [
            HeatSource(
                id=0,
                shape="circle",
                center=(0.05, 0.04),
                power=1000.0,
                radius=0.01
            )
        ]
        
        source_matrix = self.solver._generate_source_matrix(heat_sources)
        
        self.assertEqual(source_matrix.shape, (33, 33))
        self.assertGreater(np.sum(source_matrix), 0)
    
    def test_source_matrix_generation_capsule(self):
        """测试胶囊热源矩阵生成"""
        heat_sources = [
            HeatSource(
                id=0,
                shape="capsule",
                center=(0.05, 0.04),
                power=1000.0,
                length=0.03,
                width=0.008,
                rotation=0
            )
        ]
        
        source_matrix = self.solver._generate_source_matrix(heat_sources)
        
        self.assertEqual(source_matrix.shape, (33, 33))
        self.assertGreater(np.sum(source_matrix), 0)
    
    def test_source_matrix_generation_mixed(self):
        """测试混合热源矩阵生成"""
        heat_sources = [
            HeatSource(id=0, shape="rect", center=(0.03, 0.03), power=1000.0, width=0.01, height=0.01),
            HeatSource(id=1, shape="circle", center=(0.07, 0.05), power=800.0, radius=0.005),
            HeatSource(id=2, shape="capsule", center=(0.05, 0.06), power=1200.0, length=0.02, width=0.006, rotation=90)
        ]
        
        source_matrix = self.solver._generate_source_matrix(heat_sources)
        
        self.assertEqual(source_matrix.shape, (33, 33))
        self.assertGreater(np.sum(source_matrix), 0)


class TestTemperatureFieldSolver(unittest.TestCase):
    """测试温度场求解器高级接口"""
    
    def setUp(self):
        """测试前准备"""
        self.config = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(32, 32),  # 使用较小的网格以加快测试
            boundary_temperature=298.0,
            thermal_conductivity=1.0,
            tolerance=1e-8
        )
        self.solver = TemperatureFieldSolver(self.config)
    
    def test_solver_initialization(self):
        """测试求解器初始化"""
        self.assertEqual(self.solver.config, self.config)
        self.assertIsNotNone(self.solver.solver)
        self.assertIsNone(self.solver.result)
        self.assertEqual(self.solver.layout_width, 0.1)
        self.assertEqual(self.solver.layout_height, 0.08)
    
    def test_boundary_conditions_setting(self):
        """测试边界条件设置"""
        bcs = [
            BoundaryCondition(endpoints=((0.0, 0.0), (0.1, 0.0)), temperature=298.0)
        ]
        
        result = self.solver.set_boundary_conditions(bcs)
        
        self.assertEqual(result, self.solver)  # 支持链式调用
        self.assertEqual(self.solver.boundary_conditions, bcs)
    
    def test_simple_temperature_solve(self):
        """测试简单温度场求解"""
        # 创建简单的热源
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        # 求解
        result = self.solver.solve(heat_sources)
        
        # 验证结果
        self.assertTrue(result.success)
        self.assertIsNotNone(result.temperature_field)
        self.assertIsNotNone(result.source_matrix)
        self.assertIsNotNone(result.max_temperature)
        self.assertIsNotNone(result.min_temperature)
        self.assertIsNotNone(result.average_temperature)
        
        # 验证温度场形状
        self.assertEqual(result.temperature_field.shape, (32, 32))
        
        # 验证温度值合理性
        self.assertGreater(result.max_temperature, result.min_temperature)
        self.assertGreaterEqual(result.min_temperature, 298.0)  # 不应低于边界温度
    
    def test_mixed_heat_sources_solve(self):
        """测试混合热源求解"""
        heat_sources = [
            HeatSource(id=0, shape="rect", center=(0.03, 0.03), power=1000.0, width=0.01, height=0.01),
            HeatSource(id=1, shape="circle", center=(0.07, 0.05), power=800.0, radius=0.005),
            HeatSource(id=2, shape="capsule", center=(0.05, 0.06), power=1200.0, length=0.02, width=0.006, rotation=90)
        ]
        
        result = self.solver.solve(heat_sources)
        
        self.assertTrue(result.success)
        self.assertIsNotNone(result.temperature_field)
        self.assertGreater(result.max_temperature, result.min_temperature)
    
    def test_temperature_at_point(self):
        """测试获取指定点温度"""
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        result = self.solver.solve(heat_sources)
        
        # 测试获取温度
        temp = self.solver.get_temperature_at_point(0.05, 0.04)
        self.assertIsInstance(temp, float)
        self.assertGreater(temp, 298.0)
    
    def test_max_temperature_location(self):
        """测试最高温度位置"""
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        result = self.solver.solve(heat_sources)
        
        max_loc = self.solver.get_max_temperature_location()
        self.assertIsInstance(max_loc, tuple)
        self.assertEqual(len(max_loc), 2)
        self.assertGreaterEqual(max_loc[0], 0.0)
        self.assertLessEqual(max_loc[0], 0.1)
        self.assertGreaterEqual(max_loc[1], 0.0)
        self.assertLessEqual(max_loc[1], 0.08)
    
    def test_temperature_statistics(self):
        """测试温度统计信息"""
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        result = self.solver.solve(heat_sources)
        
        stats = self.solver.get_temperature_statistics()
        
        self.assertIn("max_temperature", stats)
        self.assertIn("min_temperature", stats)
        self.assertIn("average_temperature", stats)
        self.assertIn("temperature_range", stats)
        
        self.assertGreater(stats["max_temperature"], stats["min_temperature"])
        self.assertGreaterEqual(stats["min_temperature"], 298.0)
    
    def test_result_json_serialization(self):
        """测试结果JSON序列化"""
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        result = self.solver.solve(heat_sources)
        
        # 测试保存和加载
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            result.to_json(temp_path)
            loaded_result = SolverResult.from_json(temp_path)
            
            self.assertEqual(loaded_result.success, result.success)
            self.assertEqual(loaded_result.message, result.message)
            self.assertEqual(loaded_result.max_temperature, result.max_temperature)
            self.assertEqual(loaded_result.min_temperature, result.min_temperature)
            self.assertEqual(loaded_result.average_temperature, result.average_temperature)
            
            # 验证温度场数据
            np.testing.assert_array_almost_equal(
                loaded_result.temperature_field, 
                result.temperature_field, 
                decimal=6
            )
            
        finally:
            os.unlink(temp_path)
    
    def test_error_handling(self):
        """测试错误处理"""
        # 测试无效热源
        invalid_heat_sources = [
            HeatSource(
                id=0,
                shape="invalid_shape",
                center=(0.05, 0.04),
                power=1000.0
            )
        ]
        
        result = self.solver.solve(invalid_heat_sources)
        
        self.assertFalse(result.success)
        self.assertIn("不支持的形状", result.message)


class TestSolverIntegration(unittest.TestCase):
    """测试求解器集成功能"""
    
    def test_solver_with_boundary_conditions(self):
        """测试带边界条件的求解"""
        config = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(32, 32),
            boundary_temperature=298.0,
            thermal_conductivity=1.0
        )
        
        solver = TemperatureFieldSolver(config)
        
        # 设置边界条件
        bcs = [
            BoundaryCondition(endpoints=((0.0, 0.0), (0.1, 0.0)), temperature=298.0)
        ]
        solver.set_boundary_conditions(bcs)
        
        # 创建热源
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        # 求解
        result = solver.solve(heat_sources)
        
        self.assertTrue(result.success)
        self.assertIsNotNone(result.temperature_field)
    
    def test_different_thermal_conductivity(self):
        """测试不同导热系数"""
        # 低导热系数
        config_low = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(32, 32),
            boundary_temperature=298.0,
            thermal_conductivity=0.1
        )
        
        # 高导热系数
        config_high = SolverConfig(
            layout_domain=(0.1, 0.08),
            mesh_size=(32, 32),
            boundary_temperature=298.0,
            thermal_conductivity=10.0
        )
        
        heat_sources = [
            HeatSource(
                id=0,
                shape="rect",
                center=(0.05, 0.04),
                power=1000.0,
                width=0.02,
                height=0.01
            )
        ]
        
        solver_low = TemperatureFieldSolver(config_low)
        solver_high = TemperatureFieldSolver(config_high)
        
        result_low = solver_low.solve(heat_sources)
        result_high = solver_high.solve(heat_sources)
        
        self.assertTrue(result_low.success)
        self.assertTrue(result_high.success)
        
        # 低导热系数应该产生更高的温度
        self.assertGreater(result_low.max_temperature, result_high.max_temperature)


if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)
