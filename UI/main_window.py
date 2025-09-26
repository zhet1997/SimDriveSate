"""
主窗口类
包含应用程序的主要界面逻辑、工具栏、文件操作和SDF管理
"""

import sys
import os
from typing import List, Dict, Optional

import numpy as np
from PyQt6.QtWidgets import (QMainWindow, QGraphicsView, QToolBar, QFileDialog, 
                             QMessageBox, QStatusBar, QGraphicsPixmapItem)
from PyQt6.QtGui import QPainter, QColor, QPen, QAction, QFont, QPixmap
from PyQt6.QtCore import QThread, QTimer
from ui.widgets.graphics_scene import CustomGraphicsScene
from ui.components import create_component_item, ComponentItem
from ui.controls import UnifiedControlPanel
from backends.worker_thread import Worker
from ui.common import (SCENE_SCALE, DEFAULT_LAYOUT_SIZE, DEFAULT_THERMAL_CONDUCTIVITY,
                      DEFAULT_MESH_RESOLUTION, GRID_INTERVAL_METERS, Colors, Icons,
                      ComponentNames, SDFConfig, convert_element_to_meters, 
                      create_sdf_figure, create_temperature_figure, calculate_sdf_grid_shape)

# 导入新的管理器类
from graphics.scene_manager import SceneManager
from data_bridge.data_converter import DataConverter
from ui.selection_manager import SelectionManager

# 导入数据管理和后端模块
from data_bridge import load_components_from_json, save_components_to_json
from backends import ThermalSimulationBackend, FieldType
from graphics import FieldVisualizer, ThermalVisualizer, GraphicsManager

# 添加layout目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'layout'))


class MainWindow(QMainWindow):
    """主窗口类"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Satellite Component Visualization & Physics Field Prediction")
        # 🔄 调整窗口尺寸以适应三列式布局
        self.resize(1200, 700)
        # 🔧 窗口居中显示而不是硬编码位置
        self.center_on_screen()
        
        # 🔧 修复Wayland显示协议兼容性
        self.setMinimumSize(1000, 600)  # 设置最小尺寸
        self.setSizePolicy(
            self.sizePolicy().horizontalPolicy(), 
            self.sizePolicy().verticalPolicy()
        )
        
        # 初始化布局参数
        self.layout_size = DEFAULT_LAYOUT_SIZE
        self.k = DEFAULT_THERMAL_CONDUCTIVITY
        self.mesh_resolution = DEFAULT_MESH_RESOLUTION
        self.scene_scale = SCENE_SCALE
        
        # 创建中心部件和布局
        self.scene = CustomGraphicsScene()
        self.view = QGraphicsView(self.scene)
        self.setCentralWidget(self.view)
        
        # SDF背景图层
        self.sdf_background_item: Optional[QGraphicsPixmapItem] = None
        self.sdf_visible = False
        
        # 设置视图
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self.view.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        
        # 初始化管理器
        self.scene_manager = SceneManager(self.scene)
        self.data_converter = DataConverter(self.scene_scale)
        self.selection_manager = SelectionManager(self.scene)
        
        # 设置场景大小
        self._setup_scene()
        
        # 创建UI组件
        self._create_toolbar()
        self._create_unified_panels()  # 🆕 创建统一控制面板
        self._create_status_bar()
        
        # 侧边栏扩展功能已整合到主类中
        
        # 初始化工作线程
        self._setup_worker_thread()
        
        # 连接场景更新信号
        self.scene.scene_updated.connect(self.on_scene_updated)
        
        # 存储计算结果图像
        self.result_image: Optional[np.ndarray] = None
        
        # 初始化绘制模式状态
        self._current_draw_mode = None
        
        # 设置初始绘制模式为None（选择模式）
        self.set_draw_mode(None)
        
        # 初始化组件列表
        self.sidebar.update_components_list()
        
        # 初始化统一数据管理中心
        from data_bridge.component_manager import get_component_manager
        from data_bridge.data_synchronizer import get_data_synchronizer
        
        self.component_manager = get_component_manager()
        self.data_sync = get_data_synchronizer()
        
        # 连接数据变更信号到UI更新
        self.data_sync.ui_update_needed.connect(self.update_components_list)
        
        # 🆕 连接选择同步信号
        self.data_sync.selection_changed.connect(self.on_component_selected)
        self.data_sync.selection_cleared.connect(self.on_selection_cleared)
        
        print("[MainWindow] 数据管理中心初始化完成")
        
        # 添加简单的调试监控
        self.component_manager.component_added.connect(
            lambda cid: print(f"[DEBUG] 组件添加: {cid}")
        )
        self.component_manager.component_removed.connect(
            lambda cid: (
                print(f"[DEBUG] 组件删除: {cid}"),
                self.selection_manager.remove_graphics_item_by_id(cid)
            )
        )
        

        self.thermal_backend = ThermalSimulationBackend()
        # self.thermal_backend.initialize()  # 新的后端不需要初始化
        
        # 🆕 初始化图像管理器
        from graphics import get_graphics_manager
        self.graphics_manager = get_graphics_manager()
        self.graphics_manager.set_scene(self.scene)
        
        # 注册图像计算回调
        self._register_image_compute_callbacks()
    
    def center_on_screen(self):
        """将窗口居中显示在屏幕上，支持多屏环境"""
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtCore import QRect
        
        # 获取应用程序实例
        app = QApplication.instance()
        if app is None:
            return
        
        # 对于多屏环境，获取主屏幕
        screen = app.primaryScreen()
        if screen is None:
            # 如果没有主屏幕，尝试获取第一个可用屏幕
            screens = app.screens()
            if screens:
                screen = screens[0]
            else:
                return
        
        # 获取屏幕的可用几何区域（排除任务栏等）
        screen_geometry = screen.availableGeometry()
        
        # 确保窗口已经有正确的尺寸
        self.adjustSize()
        
        # 计算居中位置
        window_geometry = self.frameGeometry()
        center_point = screen_geometry.center()
        window_geometry.moveCenter(center_point)
        
        # 确保窗口完全在屏幕可见区域内
        if window_geometry.top() < screen_geometry.top():
            window_geometry.moveTop(screen_geometry.top())
        if window_geometry.left() < screen_geometry.left():
            window_geometry.moveLeft(screen_geometry.left())
        if window_geometry.right() > screen_geometry.right():
            window_geometry.moveRight(screen_geometry.right())
        if window_geometry.bottom() > screen_geometry.bottom():
            window_geometry.moveBottom(screen_geometry.bottom())
        
        # 移动窗口到计算出的位置
        self.move(window_geometry.topLeft())
        
        print(f"[窗口位置] 屏幕几何: {screen_geometry}, 窗口位置: {window_geometry.topLeft()}")
    
    def _setup_scene(self):
        """设置场景参数"""
        # 使用场景管理器设置场景
        self.scene_manager.setup_scene(self.layout_size, self.scene_scale)
    

    
    def _create_toolbar(self):
        """创建主工具栏"""
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)
        
        # JSON文件操作按钮
        load_json_action = QAction(f"{Icons.LOAD_FILE} 加载 JSON", self)
        load_json_action.triggered.connect(self.load_from_json)
        toolbar.addAction(load_json_action)
        
        save_json_action = QAction(f"{Icons.SAVE_FILE} 保存 JSON", self)
        save_json_action.triggered.connect(self.save_to_json)
        toolbar.addAction(save_json_action)
        
        # 添加分隔符
        toolbar.addSeparator()
        
        # 热仿真功能已移至右侧面板"计算温度场"按钮
    
    def _create_unified_panels(self):
        """创建统一控制面板"""
        self.control_panel = UnifiedControlPanel(self)
        # 保留sidebar引用用于其他兼容性调用（待清理）
        self.sidebar = self.control_panel
        
        # 设置输出重定向
        from data_bridge.console_output_redirect import get_output_manager
        self.output_manager = get_output_manager()
        if hasattr(self.control_panel, 'console_output'):
            self.output_manager.setup_redirection(self.control_panel)
    
    def _create_status_bar(self):
        """创建状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")
    
    def _setup_worker_thread(self):
        """设置工作线程"""
        self.thread = QThread()
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.thread.start()
        
        # 连接工作线程信号
        self.worker.computation_complete.connect(self.on_computation_complete)
        self.worker.temperature_reconstruction_complete.connect(self.on_temperature_reconstruction_complete)
    
    def toggle_draw_mode(self, mode: str):
        """切换绘制模式（支持取消选中）"""
        # 获取当前按钮状态
        current_button = getattr(self.control_panel, f'_{mode}_button', None)
        
        if not current_button:
            return
            
        # 简化逻辑：根据按钮当前状态决定操作
        if current_button.isChecked():
            # 按钮被选中，激活该模式
            print(f"[MainWindow] 激活绘制模式: {mode}")
            self.set_draw_mode(mode)
            self._current_draw_mode = mode
        else:
            # 按钮被取消选中，进入None模式
            print(f"[MainWindow] 取消绘制模式: {mode}")
            self.set_draw_mode(None)
            self._current_draw_mode = None
    
    def set_draw_mode(self, mode):
        """设置绘制模式并更新状态"""
        # 设置场景的绘制模式
        self.scene.set_draw_mode(mode)
        
        # 更新状态栏显示当前模式
        if mode is None:
            self.status_bar.showMessage(f"绘制模式: {Icons.NONE_MODE} (选择模式)")
        else:
            mode_name = ComponentNames.DISPLAY_NAMES.get(mode, mode)
            self.status_bar.showMessage(f"绘制模式: {mode_name}")
    
    def on_sdf_show_toggled(self, checked: bool):
        """SDF显示开关回调"""
        self.sdf_visible = checked
        # 🔄 SDF控件现在在右侧面板中
        self.control_panel.set_sdf_controls_visibility(checked)
        
        # 安全检查：确保对象有效且未被删除
        if self.sdf_background_item is not None:
            try:
                # 检查对象是否仍在场景中（避免访问已删除的C++对象）
                if self.sdf_background_item.scene() is not None:
                    self.sdf_background_item.setVisible(checked)
                else:
                    # 对象已被删除，重置引用
                    self.sdf_background_item = None
            except RuntimeError:
                # C++对象已被删除，重置引用
                self.sdf_background_item = None
        
        if checked:
            self.status_bar.showMessage("SDF display enabled")
        else:
            self.status_bar.showMessage("SDF display disabled")
    
    def update_components_list(self):
        """更新组件列表显示"""
        self.sidebar.update_components_list()
        
        # 🆕 同时更新图形场景中的组件显示
        self.update_graphics_components()
    
    def update_component_power(self, component_item, new_power):
        """更新组件功率值"""
        if hasattr(component_item, 'state'):
            component_item.state['power'] = new_power
            # 触发重绘以更新显示的功率值
            component_item.update()
            self.status_bar.showMessage(f"Updated power to {new_power:.1f}Wm⁻²")
    
    def update_graphics_components(self):
        """更新图形场景中所有组件的显示数据"""
        try:
            # 获取最新的组件数据
            latest_components = self.data_sync.get_all_components()
            
            # 为每个组件创建ID到数据的映射
            data_map = {comp['id']: comp for comp in latest_components}
            
            # 遍历图形场景中的所有组件项
            for item in self.scene.items():
                if hasattr(item, 'state') and 'id' in item.state:
                    component_id = item.state['id']
                    if component_id in data_map:
                        # 获取最新数据并转换为UI格式
                        latest_data = data_map[component_id]
                        ui_data = self.data_converter.convert_physical_to_ui(latest_data)
                        
                        # 更新组件项的状态数据
                        item.state.update(ui_data)
                        
                        # 触发重绘以显示最新数据
                        item.update()
            
            print(f"[主窗口] 图形组件显示已更新")
            
        except Exception as e:
            print(f"[主窗口] 更新图形组件显示失败: {e}")
    
    def set_sensor_placement_mode(self, enabled: bool):
        """设置测点放置模式"""
        # 设置场景的测点放置模式
        self.scene.set_sensor_placement_mode(enabled)
        
        # 更新测点按钮状态
        if enabled:
            # 启用测点模式
            self.control_panel.set_sensor_mode_state(True)
            
            # 取消所有绘制模式
            self.control_panel.set_drawing_mode_buttons_state(None)
            self.set_draw_mode(None)
            self.status_bar.showMessage("测点放置模式已激活 - 请在画布上点击放置测点")
        else:
            # 禁用测点模式，进入选择模式
            self.control_panel.set_sensor_mode_state(False)
            self.status_bar.showMessage("选择模式已激活")
    
    def execute_temperature_reconstruction(self):
        """执行温度场重构"""
        # 获取所有传感器
        sensors = []
        for item in self.scene.items():
            if hasattr(item, 'get_state') and item.get_state().get('type') == 'sensor':
                sensors.append(item)
        
        if len(sensors) < 1:
            QMessageBox.warning(self, "传感器不足", 
                               "温度场重构需要至少1个传感器测点！\nTemperature reconstruction requires at least 1 sensor point!")
            return
        
        try:
            # 收集传感器数据用于重构（使用用户设置的温度值）
            sensor_data = []
            for sensor in sensors:
                state = sensor.get_state()
                temperature = state.get('temperature', 0.0)  # 如果没有温度值，使用0K
                # 将像素坐标转换为网格坐标系
                pixel_coords = state['coords']
                grid_shape = calculate_sdf_grid_shape(self.layout_size)
                # 简化坐标转换：像素坐标 -> 米坐标 -> 网格坐标
                meter_coords = (pixel_coords[0] / self.scene_scale, pixel_coords[1] / self.scene_scale)
                scene_coords = (meter_coords[0] * grid_shape[0] / self.layout_size[0],
                               meter_coords[1] * grid_shape[1] / self.layout_size[1])
                sensor_data.append({
                    'position': scene_coords,
                    'temperature': temperature
                })
            
            print(f"开始温度场重构：{len(sensors)}个传感器")
            for i, data in enumerate(sensor_data):
                print(f"  传感器{i+1}: 位置={data['position']}, 温度={data['temperature']}K")
            
            self.status_bar.showMessage(f"正在执行泰森多边形温度场重构... ({len(sensors)}个测点)")
            
            # 使用工作线程执行温度重构
            grid_shape = calculate_sdf_grid_shape(self.layout_size)
            QTimer.singleShot(0, lambda: self.worker.compute_temperature_reconstruction(sensor_data, grid_shape))
            
        except Exception as e:
            QMessageBox.critical(self, "重构失败", f"温度场重构失败: {str(e)}")
    
    def _create_item_from_state(self, element_state: Dict):
        """根据元件状态创建图形项"""
        return self.data_converter.create_item_from_state(self.scene, element_state, self.layout_size)
    
    def load_from_json(self):
        """从JSON文件加载组件布局"""
            
        file_path, _ = QFileDialog.getOpenFileName(
            self, "加载JSON组件文件", "", "JSON Files (*.json)"
        )
        
        if not file_path:
            return
            
        try:
            # 使用JSON处理器加载数据为物理格式
            physical_components = load_components_from_json(file_path)
            
            # 注释：JSON加载器现在返回物理格式数据（米单位）
            # 直接存储到数据中心，UI转换在需要显示时进行
            
            # 设置场景大小
            scene_width = self.layout_size[0] * self.scene_scale
            scene_height = self.layout_size[1] * self.scene_scale
            self.scene.setSceneRect(0, 0, scene_width, scene_height)
            
            # 清空当前场景
            self.scene.clear()
            self.scene_manager.add_grid(self.layout_size, self.scene_scale)  # 重新添加网格
            
            # 🔄 加载物理格式数据到组件管理器
            print(f"[JSON加载] 加载物理格式数据 {len(physical_components)} 个组件")
            self.component_manager.load_components(physical_components)
            
            # 🔄 从数据管理器重新创建UI显示
            all_components = self.data_sync.get_all_components()
            for physical_element in all_components:
                # 将物理格式转换为UI显示格式
                ui_element_data = self.data_converter.convert_physical_to_ui(physical_element)
                self.data_converter.create_item_from_ui_state(self.scene, ui_element_data)
            
            self.status_bar.showMessage(f"从JSON文件加载了 {len(physical_components)} 个组件: {file_path}")
            
            # UI更新会通过信号自动触发，但这里手动调用确保同步
            self.update_components_list()
            
        except Exception as e:
            QMessageBox.critical(self, "加载失败", f"无法加载JSON文件: {str(e)}")
    
    def save_to_json(self):
        """保存组件布局到JSON文件"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存JSON组件文件", "", "JSON Files (*.json)"
        )
        
        if not file_path:
            return
            
        try:
            # 🔄 从数据管理器获取组件数据（新方式）
            print("[JSON保存] 从数据管理器获取组件数据")
            all_components = self.data_sync.get_all_components()
            
            if not all_components:
                QMessageBox.warning(self, "警告", "没有组件可保存")
                return
            
            print(f"[JSON保存] 准备保存 {len(all_components)} 个组件")
            
            # 注释：新的JSON处理器不需要元数据，只保存组件数据
            
            # 保存为JSON文件（自动转换为JSON格式）
            save_components_to_json(all_components, file_path)
            
            self.status_bar.showMessage(f"保存了 {len(all_components)} 个组件到JSON文件: {file_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"无法保存JSON文件: {str(e)}")
    
    def on_scene_updated(self, scene_data: List[Dict]):
        """当场景更新时，触发后台计算"""
        self.status_bar.showMessage("Computing...")
        # 使用合适的网格形状
        grid_shape = (256, 256)
        # 使用QTimer.singleShot来避免直接在信号槽中调用moveToThread
        QTimer.singleShot(0, lambda: self.worker.compute(scene_data, grid_shape))
    
    def on_computation_complete(self, result: np.ndarray):
        """当SDF计算完成时，更新状态栏并显示结果"""
        self.status_bar.showMessage("SDF Computation Complete")
        self.result_image = result
        self.update_sdf_background_image(result)
    
    def on_temperature_reconstruction_complete(self, result: np.ndarray):
        """当温度重构完成时，更新状态栏并显示结果"""
        self.status_bar.showMessage("温度场重构完成 - Temperature Reconstruction Complete")
        self.result_image = result
        # 使用新的温度场数据更新背景
        self.update_temperature_background_image(result)
    
    def update_sdf_background(self):
        """手动更新SDF背景"""
        # 🔄 从数据管理器获取组件数据（新方式）
        print("[SDF计算] 从数据管理器获取组件数据")
        components = self.data_sync.get_components_for_calculation()
        
        if not components:
            QMessageBox.information(self, "No Components", "Please add some components first!")
            return
        
        print(f"[SDF计算] 获取到 {len(components)} 个组件用于计算")
            
        self.status_bar.showMessage("Updating SDF...")
        # 计算SDF网格形状
        grid_shape = calculate_sdf_grid_shape(self.layout_size)
        QTimer.singleShot(0, lambda: self.worker.compute(components, grid_shape))
    
    def cache_field_image(self, field_type: str, data_array: np.ndarray, display_name: str = None) -> bool:
        """统一的场图像缓存方法（仅缓存，不显示）"""
        if display_name is None:
            display_name = field_type
            
        try:
            # 计算场景尺寸
            scene_width = self.layout_size[0] * self.scene_scale
            scene_height = self.layout_size[1] * self.scene_scale
            
            # 统一使用create_field_image方法
            success = self.graphics_manager.create_field_image(field_type, data_array, scene_width, scene_height)
            
            if success:
                self.status_bar.showMessage(f"{display_name} 已缓存")
            else:
                self.status_bar.showMessage(f"{display_name} 缓存失败")
            
            return success
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to cache {display_name}: {str(e)}")
            return False
    
    def display_field_image(self, field_type: str) -> bool:
        """统一的场图像显示方法"""
        try:
            success = self.graphics_manager.display_image(field_type)
            if success:
                self.sdf_visible = True  # 统一的显示状态
            return success
        except Exception as e:
            print(f"[显示图像] 失败: {e}")
            return False
    
    def clear_field_display(self):
        """清除场图像显示"""
        try:
            self.graphics_manager.clear_display()
            self.sdf_visible = False
        except Exception as e:
            print(f"[清除显示] 失败: {e}")
    
    def update_sdf_background_image(self, sdf_array: np.ndarray):
        """SDF计算完成回调 - 缓存并显示"""
        if self.cache_field_image("sdf", sdf_array, "SDF"):
            self.display_field_image("sdf")
    
    def update_temperature_background_image(self, temp_array: np.ndarray):
        """温度场计算完成回调 - 缓存并显示"""
        if self.cache_field_image("thermal", temp_array, "温度场"):
            self.display_field_image("thermal")
            
        # 温度场特有的后处理（暂时注释）
        # TODO: 考虑是否需要自动退出测点模式
        # self.set_sensor_placement_mode(False)
    
    def toggle_field_display(self, field_type: str):
        """切换场图像显示状态"""
        if self.graphics_manager.current_display == field_type:
            self.clear_field_display()
            self.status_bar.showMessage(f"{field_type} 显示已关闭")
        else:
            if self.graphics_manager.is_cached(field_type):
                self.display_field_image(field_type)
                self.status_bar.showMessage(f"{field_type} 显示已开启")
            else:
                self.status_bar.showMessage(f"{field_type} 未计算，请先计算")
    
    # === 🆕 选择同步处理方法 ===
    
    def on_component_selected(self, component_id: str):
        """处理组件被选中事件"""
        print(f"[MainWindow] 组件被选中: {component_id}")
        
        # 1. 切换侧边栏到对应标签页
        try:
            self.sidebar.select_component_tab(component_id)
        except Exception as e:
            print(f"[MainWindow] 侧边栏切换失败: {e}")
        
        # 2. 高亮对应的图形元件
        try:
            self.selection_manager.highlight_component_in_scene(component_id)
        except Exception as e:
            print(f"[MainWindow] 图形高亮失败: {e}")
    
    def on_selection_cleared(self):
        """处理选择被清除事件"""
        print("[MainWindow] 选择被清除")
        
        # 清除所有图形元件的高亮
        try:
            self.selection_manager.clear_all_highlights()
        except Exception as e:
            print(f"[MainWindow] 清除高亮失败: {e}")
    
    def _register_image_compute_callbacks(self):
        """注册图像计算回调函数"""
        # SDF计算回调
        def compute_sdf(input_data=None):
            if input_data is None:
                # 获取当前组件数据
                input_data = {
                    'components': self.data_sync.get_components_for_calculation(),
                    'layout_size': (0.1, 0.1)
                }
            
            from backends.sdf_backend import SDFBackend
            
            sdf_backend = SDFBackend()
            components = input_data['components']
            grid_shape = (50, 50)  # 默认网格大小
            
            try:
                # 🔧 传递正确的layout_size参数
                layout_size = input_data.get('layout_size', (0.1, 0.1))
                print(f"[SDF计算回调] 传递布局尺寸: {layout_size}")
                sdf_array = sdf_backend.compute(components, grid_shape, layout_size)
                
                # 🔧 恢复旧版本的尺寸适配逻辑
                # 计算场景尺寸
                scene_width = self.layout_size[0] * self.scene_scale
                scene_height = self.layout_size[1] * self.scene_scale
                
                # 使用专门的SDF图像创建函数（包含尺寸适配）
                from ui.common import create_sdf_figure
                pixmap = create_sdf_figure(sdf_array, scene_width, scene_height)
                
                print(f"[SDF计算] 图像尺寸: {pixmap.width()}x{pixmap.height()}, 场景尺寸: {scene_width}x{scene_height}")
                
                return pixmap
            except Exception as e:
                print(f"[SDF计算] 失败: {e}")
                return None
        
        # 温度场计算回调
        def compute_temperature(input_data=None):
            if input_data is None:
                # 🔧 使用新的数据格式化方式
                print("[温度场计算回调] 使用ThermalFormatConverter进行数据格式化")
                json_components = self.data_sync.get_components_for_json_export()
                
                # 使用迁移后的热仿真格式化器
                # 添加backend路径
                import sys
                import os
                sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
                from backend.thermal.thermal_format_converter import ThermalFormatConverter
                input_data = ThermalFormatConverter.create_thermal_simulation_input(
                    json_components=json_components,
                    layout_domain=self.layout_size,  # 使用当前布局尺寸
                    boundary_temperature=298.0  # 默认室温
                )
                print(f"[温度场计算回调] 格式化后的数据: layout_domain={input_data.get('layout_domain')}, 组件数={len(input_data.get('components', []))}")
                
                # 🔧 添加详细的输入数据日志
                print(f"[温度场计算回调] 输入组件数据:")
                formatted_components = input_data.get('components', [])
                for i, comp in enumerate(formatted_components[:3]):  # 只显示前3个组件
                    print(f"  组件{i}: center={comp.get('center')}, power={comp.get('power')}, shape={comp.get('shape')}")
            
            if self.thermal_backend:
                from backends.base_backend import FieldType
                # 🔧 使用与旧版本相同的网格尺寸
                grid_shape = (256, 256)  # 与旧版本保持一致
                result = self.thermal_backend.compute_field(input_data, FieldType.TEMPERATURE, grid_shape)
                
                if result.is_valid():
                    # 🔧 使用与热仿真按钮完全相同的显示路径
                    print(f"[温度场计算] 计算成功，使用专业显示路径")
                    
                    # 直接调用热仿真的显示方法
                    self._display_thermal_result(result)
                    
                    # 为了与ImageManager兼容，仍然返回图像
                    # 但实际显示已经通过_display_thermal_result完成
                    if isinstance(result.field_data, np.ndarray):
                        # 计算场景尺寸
                        scene_width = self.layout_size[0] * self.scene_scale
                        scene_height = self.layout_size[1] * self.scene_scale
                        
                        # 使用专门的温度场图像创建函数
                        from ui.common import create_temperature_figure
                        pixmap = create_temperature_figure(result.field_data, scene_width, scene_height)
                        
                        print(f"[温度场计算] 图像尺寸: {pixmap.width()}x{pixmap.height()}, 场景尺寸: {scene_width}x{scene_height}")
                        return pixmap
                    else:
                        return result.field_data  # 已经是QPixmap
                else:
                    print(f"[温度场计算] 失败: {result.error_info}")
                    return None
            else:
                print("[温度场计算] 热仿真后端未可用")
                return None
        
        # 泰森多边形计算回调
        def compute_voronoi(input_data=None):
            if input_data is None:
                input_data = {
                    'components': self.data_sync.get_components_for_calculation(),
                    'layout_size': (0.1, 0.1)
                }
            
            from backends.voronoi_backend import VoronoiBackend
            from backends.base_backend import FieldType
            
            voronoi_backend = VoronoiBackend()
            result = voronoi_backend.compute_field(input_data, FieldType.VORONOI)
            
            if result.is_valid():
                # 🔧 泰森多边形已经返回QPixmap，但可能需要尺寸检查
                pixmap = result.field_data
                if isinstance(pixmap, QPixmap):
                    scene_width = self.layout_size[0] * self.scene_scale
                    scene_height = self.layout_size[1] * self.scene_scale
                    print(f"[泰森多边形计算] 图像尺寸: {pixmap.width()}x{pixmap.height()}, 场景尺寸: {scene_width}x{scene_height}")
                
                return result.field_data  # QPixmap
            else:
                print(f"[泰森多边形计算] 失败: {result.error_info}")
                return None
        
        # 温度场预测计算回调
        def compute_pod_temperature(input_data=None):
            if input_data is None:
                # 获取组件数据并转换为POD API格式
                print("[温度场预测计算回调] 开始数据准备")
                dg_components = self.data_sync.get_components_for_calculation()
                
                if not dg_components:
                    print("[温度场预测计算回调] 错误: 没有组件数据")
                    return None
                
                input_data = {
                    'components': dg_components,
                    'layout_size': self.layout_size
                }
                print(f"[温度场预测计算回调] 准备计算 {len(dg_components)} 个组件的POD温度场")
            
            try:
                # 导入POD后端
                from backends.pod_temperature_backend import PODTemperatureBackend
                from backends.base_backend import FieldType
                
                # 创建POD后端实例
                pod_backend = PODTemperatureBackend()
                
                # 初始化后端
                if not pod_backend.initialize():
                    print("[温度场预测] 后端初始化失败")
                    return None
                
                # 温度场预测
                grid_shape = (256, 256)  # 与原始温度场保持一致
                result = pod_backend.compute_field(input_data, FieldType.TEMPERATURE, grid_shape)
                
                if result.is_valid():
                    print(f"[温度场预测] 计算成功")
                    print(f"  温度范围: [{result.metadata.get('min_temperature', 0):.2f}, {result.metadata.get('max_temperature', 0):.2f}]K")
                    
                    # 将结果转换为QPixmap
                    if isinstance(result.field_data, np.ndarray):
                        # 计算场景尺寸
                        scene_width = self.layout_size[0] * self.scene_scale
                        scene_height = self.layout_size[1] * self.scene_scale
                        
                        # 使用专门的温度场图像创建函数
                        from ui.common import create_temperature_figure
                        pixmap = create_temperature_figure(result.field_data, scene_width, scene_height)
                        
                        print(f"[温度场预测] 图像尺寸: {pixmap.width()}x{pixmap.height()}, 场景尺寸: {scene_width}x{scene_height}")
                        return pixmap
                    else:
                        return result.field_data  # 已经是QPixmap
                else:
                    print(f"[温度场预测] 失败: {result.error_info}")
                    return None
                    
            except Exception as e:
                print(f"[温度场预测] 异常: {e}")
                import traceback
                traceback.print_exc()
                return None
        
        # POD重构计算回调
        def compute_pod_reconstruction(input_data=None):
            # 收集所有传感器数据
            print("[POD重构计算回调] 开始收集传感器数据")
            sensors = []
            for item in self.scene.items():
                if hasattr(item, 'get_state') and item.get_state().get('type') == 'sensor':
                    sensors.append(item)
            
            if not sensors:
                print("[POD重构计算回调] 错误: 没有传感器数据")
                return None
            
            # 准备测点数据
            measurement_points = []
            temperature_values = []
            
            for sensor in sensors:
                state = sensor.get_state()
                temperature = state.get('temperature', 298.0)  # 默认室温
                
                # 获取像素坐标并转换为POD API需要的坐标系(0-255)
                pixel_coords = state['coords']
                
                # 转换坐标系：像素坐标 → POD网格坐标 (0-255)
                scene_width = self.layout_size[0] * self.scene_scale
                scene_height = self.layout_size[1] * self.scene_scale
                
                grid_x = (pixel_coords[0] / scene_width) * 255
                grid_y = (pixel_coords[1] / scene_height) * 255
                
                # 边界检查
                grid_x = max(0, min(255, grid_x))
                grid_y = max(0, min(255, grid_y))
                
                measurement_points.append((grid_x, grid_y))
                temperature_values.append(temperature)
            
            print(f"[POD重构计算回调] 收集到 {len(measurement_points)} 个测点")
            print(f"  温度范围: [{min(temperature_values):.2f}, {max(temperature_values):.2f}]K")
            
            try:
                # 导入POD后端
                from backends.pod_temperature_backend import PODTemperatureBackend
                
                # 创建POD后端实例
                pod_backend = PODTemperatureBackend()
                
                # 初始化后端
                if not pod_backend.initialize():
                    print("[POD重构] 后端初始化失败")
                    return None
                
                # 执行GA重构
                result = pod_backend.reconstruct_temperature_field(
                    measurement_points,
                    temperature_values
                )
                
                if result.is_valid():
                    print(f"[POD重构] GA重构成功")
                    print(f"  重构温度范围: [{result.metadata.get('min_temperature', 0):.2f}, {result.metadata.get('max_temperature', 0):.2f}]K")
                    print(f"  测点平均误差: {result.metadata.get('validation_metrics', {}).get('point_mae', 0):.4f}")
                    
                    # 将结果转换为QPixmap
                    if isinstance(result.field_data, np.ndarray):
                        # 计算场景尺寸
                        scene_width = self.layout_size[0] * self.scene_scale
                        scene_height = self.layout_size[1] * self.scene_scale
                        
                        # 使用专门的温度场图像创建函数
                        from ui.common import create_temperature_figure
                        pixmap = create_temperature_figure(result.field_data, scene_width, scene_height)
                        
                        print(f"[POD重构] 图像尺寸: {pixmap.width()}x{pixmap.height()}, 场景尺寸: {scene_width}x{scene_height}")
                        return pixmap
                    else:
                        return result.field_data  # 已经是QPixmap
                else:
                    print(f"[POD重构] 失败: {result.error_info}")
                    return None
                    
            except Exception as e:
                print(f"[POD重构] 异常: {e}")
                import traceback
                traceback.print_exc()
                return None
        
        # 注册回调
        # 注册计算回调已简化到graphics_manager内部

    
    def closeEvent(self, event):
        """关闭窗口时，退出工作线程和清理资源"""
        self.thread.quit()
        self.thread.wait()
        
        # 🆕 清理输出重定向
        if hasattr(self, 'output_manager'):
            self.output_manager.cleanup()
        
        event.accept()
    
    def sample_temperatures_from_pod_field(self, sensors):
        """从POD温度场为传感器采样温度值
        
        Args:
            sensors: 传感器列表
            
        Returns:
            int: 成功更新的传感器数量
        """
        # 获取图像管理器
        from graphics import get_graphics_manager
        graphics_manager = get_graphics_manager()
        
        # 检查POD温度场是否存在
        if not graphics_manager.is_cached('pod_temperature'):
            raise RuntimeError("POD温度场未计算，请先计算POD温度场")
        
        # 获取POD温度场数据
        try:
            # 通过POD后端重新计算以获取原始数组数据
            from backends.pod_temperature_backend import PODTemperatureBackend
            
            pod_backend = PODTemperatureBackend()
            if not pod_backend.initialize():
                raise RuntimeError("POD后端初始化失败")
            
            # 获取当前组件数据
            dg_components = self.data_sync.get_components_for_calculation()
            if not dg_components:
                raise RuntimeError("没有组件数据")
            
            input_data = {
                'components': dg_components,
                'layout_size': self.layout_size
            }
            
            # 重新计算温度场获取数组数据
            grid_shape = (256, 256)
            result = pod_backend.compute_field(input_data, pod_backend.get_supported_field_types()[0], grid_shape)
            
            if not result.is_valid():
                raise RuntimeError(f"温度场计算失败: {result.error_info}")
            
            temp_field = result.field_data
            print(f"[温度采样] 获取到温度场数据: {temp_field.shape}")
            
        except Exception as e:
            raise RuntimeError(f"获取温度场数据失败: {str(e)}")
        
        # 为每个传感器采样温度
        success_count = 0
        scene_width = self.layout_size[0] * self.scene_scale
        scene_height = self.layout_size[1] * self.scene_scale
        
        for sensor in sensors:
            try:
                state = sensor.get_state()
                pixel_coords = state['coords']
                
                # 坐标转换：像素坐标 → 温度场网格坐标
                norm_x = pixel_coords[0] / scene_width
                norm_y = pixel_coords[1] / scene_height
                
                # 网格坐标 (0-255)
                grid_x = int(norm_x * 255)
                grid_y = int(norm_y * 255)
                
                # 边界检查
                grid_x = max(0, min(255, grid_x))
                grid_y = max(0, min(255, grid_y))
                
                # 从温度场采样
                sampled_temp = float(temp_field[grid_y, grid_x])
                
                # 更新传感器温度
                state['temperature'] = sampled_temp
                sensor.set_state(state)  # 使用正确的方法名
                
                print(f"[温度采样] 传感器({pixel_coords[0]:.0f},{pixel_coords[1]:.0f}) -> 网格({grid_x},{grid_y}) -> {sampled_temp:.2f}K")
                success_count += 1
                
            except Exception as e:
                print(f"[温度采样] 传感器采样失败: {e}")
                continue
        
        # 更新传感器显示
        self.sidebar.update_sensor_list()
        
        # 强制刷新场景以更新温度显示
        self.scene.update()
        for view in self.scene.views():
            view.update()
        
        print(f"[温度采样] 完成，成功更新 {success_count}/{len(sensors)} 个传感器")
        return success_count