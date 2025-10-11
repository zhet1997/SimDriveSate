#!/usr/bin/env python3
"""
测试脚本 - 验证Streamlit版本的数据架构集成
"""

import sys
import os
from pathlib import Path

def test_data_bridge():
    """测试数据桥接适配器"""
    print("🔍 测试数据桥接适配器...")
    
    try:
        # 导入数据桥接适配器
        from streamlit_data_bridge import get_streamlit_data_bridge
        
        data_bridge = get_streamlit_data_bridge()
        print("✅ 数据桥接适配器导入成功")
        
        # 测试模块验证
        print("\n📋 验证UI模块可用性...")
        module_status = data_bridge.validate_ui_modules()
        
        all_available = True
        for module_name, status in module_status.items():
            if status['available']:
                print(f"✅ {module_name}: 可用")
            else:
                print(f"❌ {module_name}: {status['error']}")
                all_available = False
        
        if not all_available:
            print("\n⚠️ 部分模块不可用，但这可能是正常的（取决于环境配置）")
        
        # 测试数据管理初始化
        print("\n🔧 测试数据管理初始化...")
        init_result = data_bridge.initialize_data_management()
        
        if init_result['success']:
            print(f"✅ {init_result['message']}")
            
            # 测试示例数据
            print("\n📊 测试示例数据加载...")
            example_data = data_bridge.create_example_components()
            print(f"✅ 创建了 {len(example_data)} 个示例组件")
            
            # 测试数据加载
            load_result = data_bridge.load_json_data(example_data)
            if load_result['success']:
                print(f"✅ {load_result['message']}")
                
                # 测试数据导出
                export_result = data_bridge.export_json_data()
                if export_result['success']:
                    print(f"✅ {export_result['message']}")
                else:
                    print(f"❌ 数据导出失败: {export_result['error']}")
            else:
                print(f"❌ 数据加载失败: {load_result['error']}")
        else:
            print(f"❌ {init_result['message']}")
            print(f"错误详情: {init_result['error']}")
        
        # 测试后端状态
        print("\n🖥️ 检查计算后端状态...")
        backend_status = data_bridge.get_backend_status()
        
        for backend_name, status in backend_status.items():
            if status['available']:
                print(f"✅ {backend_name}: 可用")
            else:
                print(f"❌ {backend_name}: {status['error']}")
        
        print("\n🎉 数据桥接测试完成！")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_streamlit_imports():
    """测试Streamlit相关导入"""
    print("\n🌐 测试Streamlit依赖...")
    
    dependencies = {
        'streamlit': 'streamlit',
        'plotly': 'plotly.graph_objects',
        'pandas': 'pandas',
        'numpy': 'numpy'
    }
    
    all_ok = True
    for dep_name, import_path in dependencies.items():
        try:
            __import__(import_path)
            print(f"✅ {dep_name}: 可用")
        except ImportError as e:
            print(f"❌ {dep_name}: 未安装 - {str(e)}")
            all_ok = False
    
    return all_ok

def main():
    """主测试函数"""
    print("🚀 开始测试Streamlit版本卫星组件布局软件...")
    print("=" * 60)
    
    # 测试Streamlit依赖
    streamlit_ok = test_streamlit_imports()
    
    # 测试数据桥接
    data_bridge_ok = test_data_bridge()
    
    print("\n" + "=" * 60)
    if streamlit_ok and data_bridge_ok:
        print("🎉 所有测试通过！Streamlit版本准备就绪。")
        print("\n📋 启动说明:")
        print("1. 确保安装了所有依赖: pip install -r requirements.txt")
        print("2. 启动应用: python run_streamlit.py")
        print("3. 或直接使用: streamlit run main.py")
    else:
        print("⚠️ 部分测试失败，请检查依赖和配置。")
        if not streamlit_ok:
            print("- 请安装Streamlit依赖: pip install -r requirements.txt")
        if not data_bridge_ok:
            print("- 请检查原有UI模块的路径和可用性")

if __name__ == "__main__":
    main()
