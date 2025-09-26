"""
统一控件库 - 合并所有面板功能为统一架构
"""

from typing import TYPE_CHECKING, Dict, Optional
import numpy as np
from PyQt6.QtWidgets import (QDockWidget, QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QButtonGroup, QFrame, QCheckBox, QScrollArea,
                             QDoubleSpinBox, QTabWidget, QTableWidget, QTableWidgetItem,
                             QHeaderView, QFormLayout, QGridLayout, QTextEdit, QSplitter)
from PyQt6.QtCore import Qt, pyqtSignal
from ui.common import StyleSheets, Icons, ComponentNames

if TYPE_CHECKING:
    from main_window import MainWindow


class UnifiedControlPanel:
    """统一控制面板 - 合并左右侧面板功能"""
    
    def __init__(self, main_window: 'MainWindow'):
        self.main_window = main_window
        
        # 面板状态
        self.component_id_to_tab_index: Dict[str, int] = {}
        
        # 控件引用
        self.sidebar_dock = None
        self.right_dock = None
        
        # 初始化面板
        self.setup_panels()
    
    def setup_panels(self):
        """设置所有控制面板"""
        self.create_left_sidebar()
        self.create_right_panel()
    
    # === 左侧边栏功能 ===
    
    def create_left_sidebar(self):
        """创建左侧边栏"""
        self.sidebar_dock = QDockWidget("控制面板", self.main_window)
        self.sidebar_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | 
                                         Qt.DockWidgetArea.RightDockWidgetArea)
        
        # 主标签页
        self.main_tabs = QTabWidget()
        self.main_tabs.setStyleSheet(StyleSheets.TAB_WIDGET)
        
        # 创建标签页
        self.main_tabs.addTab(self._create_component_layout_tab(), "元件布局")
        self.main_tabs.addTab(self._create_temperature_tab(), "温度重构")
        
        self.sidebar_dock.setWidget(self.main_tabs)
        self.main_window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.sidebar_dock)
    
    def _create_component_layout_tab(self) -> QWidget:
        """创建元件布局标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 绘制模式控制
        self._add_drawing_mode_section(layout)
        self._add_separator(layout)
        
        # 组件管理区域
        self._add_components_tabs_section(layout)
        
        layout.addStretch()
        return widget
    
    def _create_temperature_tab(self) -> QWidget:
        """创建温度重构标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 测点放置模式
        self._add_sensor_mode_section(layout)
        self._add_separator(layout)
        
        # 重构控制
        self._add_reconstruction_section(layout)
        self._add_separator(layout)
        
        # 测点管理
        self._add_sensors_tabs_section(layout)
        
        layout.addStretch()
        return widget
    
    # === 右侧面板功能 ===
    
    def create_right_panel(self):
        """创建右侧面板"""
        self.right_dock = QDockWidget("可视化控制 & 输出", self.main_window)
        self.right_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | 
                                       Qt.DockWidgetArea.RightDockWidgetArea)
        
        main_widget = QWidget()
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 可视化控制区域
        visualization_widget = self._create_visualization_control_section()
        splitter.addWidget(visualization_widget)
        
        # 控制台输出区域
        console_widget = self._create_console_output_section()
        splitter.addWidget(console_widget)
        
        # 设置分割比例
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        
        main_layout = QVBoxLayout(main_widget)
        main_layout.addWidget(splitter)
        
        self.right_dock.setWidget(main_widget)
        self.main_window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.right_dock)
    
    # === 共享的工具方法 ===
    
    def create_styled_button(self, text: str, style_type: str = "default") -> QPushButton:
        """创建样式化按钮"""
        button = QPushButton(text)
        
        if style_type == "drawing":
            button.setStyleSheet(StyleSheets.DRAWING_MODE_BUTTON)
        elif style_type == "compute":
            button.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #E8F4F8, stop:1 #D1E7DD);
                    border: 1px solid #75B798;
                    border-radius: 4px;
                    padding: 6px 12px;
                    font-size: 12px;
                    color: #2D5016;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #D1E7DD, stop:1 #A3CFBB);
                }
            """)
        elif style_type == "delete":
            button.setStyleSheet(StyleSheets.DELETE_COMPONENT_BUTTON)
        else:
            button.setStyleSheet(StyleSheets.GENERAL_BUTTON)
        
        return button
    
    def create_property_table(self, data: Dict) -> QTableWidget:
        """创建属性表格"""
        table = QTableWidget(0, 2)
        table.setHorizontalHeaderLabels(["属性", "值"])
        table.horizontalHeader().setStretchLastSection(True)
        table.setStyleSheet(StyleSheets.PROPERTY_TABLE)
        
        # 先填充数据，再连接信号，避免初始化时触发修改事件
        comp_type = data.get('type', 'unknown')
        center = data.get('center', [0, 0])
        
        self._add_property_row(table, "类型", comp_type, editable=False)
        self._add_property_row(table, "位置", f"({center[0]:.3f}, {center[1]:.3f})m", editable=False)
        
        # 根据组件类型添加特有属性
        if comp_type == 'radiator':
            # 散热器特有属性
            cooling_temp = data.get('cooling_temperature', 273.0)
            length = data.get('length', 0)
            self._add_property_row(table, "散热温度", f"{cooling_temp:.1f}K", editable=True)
            self._add_property_row(table, "长度", f"{length:.3f}m", editable=False)
        else:
            # 其他组件显示功率
            power = data.get('power', 0)
            self._add_property_row(table, "功率", f"{power:.1f}Wm⁻²", editable=True)
        
        # 数据填充完毕后再连接信号，避免初始化时触发修改事件
        table.cellChanged.connect(lambda row, col: self._on_property_changed(table, data.get('id'), row, col))
        
        return table
    
    def _add_property_row(self, table: QTableWidget, name: str, value: str, editable: bool = True):
        """添加属性行"""
        row = table.rowCount()
        table.insertRow(row)
        
        # 属性名称（不可编辑）
        name_item = QTableWidgetItem(str(name))
        name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        table.setItem(row, 0, name_item)
        
        # 属性值（根据editable参数决定是否可编辑）
        value_item = QTableWidgetItem(str(value))
        if not editable:
            value_item.setFlags(value_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        table.setItem(row, 1, value_item)
    
    def _add_separator(self, layout: QVBoxLayout):
        """添加分隔符"""
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        separator.setStyleSheet("color: #cccccc;")
        layout.addWidget(separator)
    
    def _add_section_title(self, layout: QVBoxLayout, title: str):
        """添加区域标题"""
        label = QLabel(title)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(StyleSheets.SECTION_LABEL)
        layout.addWidget(label)
    
    # === 具体功能区域创建 ===
    
    def _add_drawing_mode_section(self, layout: QVBoxLayout):
        """添加绘制模式区域"""
        self._add_section_title(layout, "绘制模式 Drawing Mode")
        
        # 按钮组（允许不选择任何按钮）
        self.drawing_button_group = QButtonGroup()
        self.drawing_button_group.setExclusive(False)  # 允许所有按钮都不选中
        
        # 创建网格布局容纳绘制按钮
        grid_widget = QWidget()
        grid_layout = QGridLayout(grid_widget)
        grid_layout.setSpacing(5)
        
        # 绘制模式按钮
        buttons_info = [
            ("🔲 矩形", "rect", StyleSheets.RECT_BUTTON, 0, 0),
            ("⭕ 圆形", "circle", StyleSheets.CIRCLE_BUTTON, 0, 1),
            ("💊 胶囊", "capsule", StyleSheets.CAPSULE_BUTTON, 1, 0),
            ("📐 散热器", "radiator", StyleSheets.RADIATOR_BUTTON, 1, 1)
        ]
        
        for text, mode, style, row, col in buttons_info:
            button = QPushButton(text)
            button.setCheckable(True)
            button.setStyleSheet(style)
            button.setMinimumHeight(40)
            button.clicked.connect(lambda checked, m=mode: self._handle_drawing_button_click(m))
            
            self.drawing_button_group.addButton(button)
            grid_layout.addWidget(button, row, col)
            
            # 保存按钮引用
            setattr(self, f"_{mode}_button", button)
        
        layout.addWidget(grid_widget)
    
    def _add_components_tabs_section(self, layout: QVBoxLayout):
        """添加组件标签页区域"""
        self._add_section_title(layout, "组件管理 Components")
        
        # 创建组件标签页
        self.components_tabs = QTabWidget()
        self.components_tabs.setStyleSheet(StyleSheets.TAB_WIDGET)
        self.components_tabs.setTabPosition(QTabWidget.TabPosition.North)
        
        # 连接标签页切换信号到选择事件
        self.components_tabs.currentChanged.connect(self._on_tab_changed)
        
        # 添加滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setWidget(self.components_tabs)
        scroll_area.setMinimumHeight(300)
        
        layout.addWidget(scroll_area)
    
    def _add_sensor_mode_section(self, layout: QVBoxLayout):
        """添加测点放置模式区域"""
        self._add_section_title(layout, "测点放置模式 Sensor Placement")
        
        self.sensor_button = self.create_styled_button("🎯 测点放置", "drawing")
        self.sensor_button.setCheckable(True)
        self.sensor_button.clicked.connect(self._toggle_sensor_mode)
        
        layout.addWidget(self.sensor_button)
    
    def _add_reconstruction_section(self, layout: QVBoxLayout):
        """添加重构控制区域"""
        self._add_section_title(layout, "重构控制 Reconstruction")
        
        self.temperature_reconstruct_button = self.create_styled_button("🔄 温度场重构", "compute")
        self.temperature_reconstruct_button.clicked.connect(self._start_temperature_reconstruction)
        
        layout.addWidget(self.temperature_reconstruct_button)
    
    def _add_sensors_tabs_section(self, layout: QVBoxLayout):
        """添加测点标签页区域"""
        self._add_section_title(layout, "测点管理 Sensors")
        
        self.sensors_tabs = QTabWidget()
        self.sensors_tabs.setStyleSheet(StyleSheets.TAB_WIDGET)
        self.sensors_tabs.setTabPosition(QTabWidget.TabPosition.South)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(self.sensors_tabs)
        scroll_area.setMinimumHeight(200)
        
        layout.addWidget(scroll_area)
    
    def _create_visualization_control_section(self) -> QWidget:
        """创建可视化控制区域"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 图像计算控制
        self._add_section_title(layout, "图像计算控制")
        
        # 创建图像控制面板
        self.image_control_panel = ImageControlPanel()
        self.image_control_panel.compute_requested.connect(self._handle_image_compute)
        self.image_control_panel.display_changed.connect(self._handle_image_display)
        
        layout.addWidget(self.image_control_panel)
        
        return widget
    
    def _create_console_output_section(self) -> QWidget:
        """创建控制台输出区域"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        self._add_section_title(layout, "实时输出 Console Output")
        
        # 控制台文本框
        self.console_output = QTextEdit()
        self.console_output.setReadOnly(True)
        self.console_output.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #ffffff;
                font-family: 'Courier New', monospace;
                font-size: 10px;
                border: 1px solid #555555;
            }
        """)
        
        layout.addWidget(self.console_output)
        
        return widget
    
    # === 事件处理方法 ===
    
    def _set_drawing_mode(self, mode: str):
        """设置绘制模式"""
        if hasattr(self.main_window, 'scene'):
            self.main_window.scene.set_draw_mode(mode)
        print(f"[控制面板] 设置绘制模式: {mode}")
    
    # === 新增公共API方法 ===
    
    def _handle_drawing_button_click(self, mode: str):
        """处理绘制按钮点击 - 统一的互斥和切换逻辑"""
        clicked_button = getattr(self, f'_{mode}_button', None)
        if not clicked_button:
            return
            
        # 如果按钮被选中，先取消所有其他按钮
        if clicked_button.isChecked():
            # 取消其他按钮
            mode_buttons = ['rect', 'circle', 'capsule', 'radiator']
            for other_mode in mode_buttons:
                if other_mode != mode:
                    other_button = getattr(self, f'_{other_mode}_button', None)
                    if other_button and other_button.isChecked():
                        other_button.setChecked(False)
        
        # 转发给主窗口处理
        self.main_window.toggle_draw_mode(mode)

    def set_drawing_mode_buttons_state(self, active_mode: Optional[str]):
        """统一设置绘制模式按钮状态"""
        mode_buttons = {
            'rect': getattr(self, '_rect_button', None),
            'circle': getattr(self, '_circle_button', None),
            'capsule': getattr(self, '_capsule_button', None),
            'radiator': getattr(self, '_radiator_button', None)
        }
        
        for mode, button in mode_buttons.items():
            if button:
                button.setChecked(mode == active_mode)
    
    def set_sensor_mode_state(self, sensor_active: bool):
        """设置传感器模式状态"""
        if hasattr(self, 'sensor_button'):
            self.sensor_button.setChecked(sensor_active)
    
    def set_sdf_controls_visibility(self, visible: bool):
        """设置SDF控制组件可见性"""
        # 注意：SDF控制现在在右侧面板，这里预留接口
        pass
    
    def _toggle_sensor_mode(self, checked: bool):
        """切换测点模式"""
        if hasattr(self.main_window, 'scene'):
            self.main_window.scene.set_sensor_placement_mode(checked)
        print(f"[控制面板] 测点模式: {'开启' if checked else '关闭'}")
    
    def _start_temperature_reconstruction(self):
        """开始温度重构"""
        print("[控制面板] 开始温度重构")
        # 调用主窗口的重构方法
        if hasattr(self.main_window, 'execute_temperature_reconstruction'):
            self.main_window.execute_temperature_reconstruction()
    
    def _handle_image_compute(self, image_type: str):
        """处理图像计算请求"""
        print(f"[控制面板] 计算图像: {image_type}")
        
        if image_type == "sdf":
            success = self._compute_sdf_field()
        elif image_type == "temperature":
            success = self._compute_temperature_field()
        elif image_type == "pod_temperature":
            success = self._compute_pod_temperature_field()
        elif image_type == "pod_reconstruction":
            success = self._compute_pod_reconstruction_field()
        else:
            print(f"[控制面板] 暂不支持类型: {image_type}")
            success = False
        
        print(f"[控制面板] 图像计算{'成功' if success else '失败'}: {image_type}")
    
    def _compute_sdf_field(self) -> bool:
        """计算SDF场数据并显示"""
        from backends import SDFBackend
        from graphics import get_graphics_manager
        from ui.common import calculate_sdf_grid_shape
        
        # 从数据中心获取物理格式组件数据
        physical_components = self.main_window.data_sync.get_all_components()
        layout_size = self.main_window.layout_size
        grid_shape = calculate_sdf_grid_shape(layout_size)
        
        print(f"[控制面板] SDF计算: {len(physical_components)}个组件, 网格{grid_shape}")
        
        # 计算SDF数值数组
        sdf_backend = SDFBackend()
        sdf_array = sdf_backend.compute(physical_components, grid_shape, layout_size)
        
        # 创建图像
        graphics_manager = get_graphics_manager()
        scene_width = layout_size[0] * self.main_window.scene_scale
        scene_height = layout_size[1] * self.main_window.scene_scale
        
        return graphics_manager.create_field_image("sdf", sdf_array, scene_width, scene_height)
    
    def _compute_temperature_field(self) -> bool:
        """计算温度场数据并显示"""
        from backends import ThermalBackend
        import json
        import tempfile
        import os
        
        # 获取组件数据
        json_components = self.main_window.data_sync.get_components_for_json_export()
        if not json_components:
            print("[控制面板] 温度场计算失败：没有组件数据")
            return False
        
        print(f"[控制面板] 温度场计算: {len(json_components)}个组件")
        
        # 🔧 临时调试：输出JSON数据到文件
        temp_file = os.path.join(tempfile.gettempdir(), "debug_thermal_input.json")
        try:
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(json_components, f, indent=2, ensure_ascii=False)
            print(f"[调试] JSON数据已保存到: {temp_file}")
            
            # 详细输出组件信息
            print("[调试] 组件详细信息:")
            for i, comp in enumerate(json_components):
                print(f"  组件{i}: {comp}")
                missing_fields = []
                if 'type' not in comp:
                    missing_fields.append('type')
                if 'shape' not in comp:
                    missing_fields.append('shape')
                if 'center' not in comp:
                    missing_fields.append('center')
                if missing_fields:
                    print(f"    缺少字段: {missing_fields}")
        except Exception as e:
            print(f"[调试] 保存JSON文件失败: {e}")
        
        print(f"[控制面板] 温度场计算: {len(json_components)}个组件")
        
        # 使用现有的热仿真后端
        thermal_backend = ThermalBackend()
        grid_shape = (256, 256)
        layout_domain = self.main_window.layout_size
        
        # 直接获取numpy数组
        temp_array = thermal_backend.compute(
            json_components=json_components,
            grid_shape=grid_shape,
            layout_domain=layout_domain,
            boundary_temperature=298.0
        )
        
        print(f"[控制面板] 温度场计算完成: {temp_array.shape}, 范围: {temp_array.min():.1f}-{temp_array.max():.1f}K")
        
        # 触发统一的缓存和显示
        if self.main_window.cache_field_image("temperature", temp_array, "温度场"):
            self.main_window.display_field_image("temperature")
            return True
        else:
            return False
    
    def _compute_pod_temperature_field(self) -> bool:
        """计算POD温度场预测数据并显示"""
        from backends.pod_temperature_backend import PODTemperatureBackend
        
        print("[控制面板] 开始POD温度场预测...")
        
        # 1. 获取组件数据
        json_components = self.main_window.data_sync.get_components_for_json_export()
        if not json_components:
            print("[控制面板] POD温度场预测失败：没有组件数据")
            return False
        
        print(f"[控制面板] POD温度场预测: {len(json_components)}个组件")
        
        # 2. 使用POD后端计算
        try:
            pod_backend = PODTemperatureBackend()
            temp_array = pod_backend.compute(
                json_components=json_components,
                grid_shape=(256, 256),
                layout_domain=self.main_window.layout_size
            )
            
            print(f"[控制面板] POD预测完成: {temp_array.shape}, 范围: {temp_array.min():.1f}-{temp_array.max():.1f}K")
            
            # 3. 复用现有显示机制
            if self.main_window.cache_field_image("pod_temperature", temp_array, "温度场预测"):
                self.main_window.display_field_image("pod_temperature")
                return True
            else:
                return False
                
        except Exception as e:
            print(f"[控制面板] POD温度场预测失败: {e}")
            return False
    
    def _compute_pod_reconstruction_field(self) -> bool:
        """计算POD温度场反演数据并显示"""
        print("[控制面板] POD温度场反演计算 - 待实现")
        # TODO: 实现POD温度场反演逻辑
        return False
    
    def _handle_image_display(self, image_type: str):
        """处理图像显示请求"""
        print(f"[控制面板] 显示图像: {image_type}")
        
        # 获取图像管理器
        from graphics import get_graphics_manager
        graphics_manager = get_graphics_manager()
        
        if image_type == "":
            # 清除显示
            graphics_manager.clear_display()
        else:
            # 显示指定图像
            success = graphics_manager.display_image(image_type)
            if not success:
                print(f"[控制面板] {image_type} 显示失败")
                # 清除勾选状态
                if hasattr(self, 'image_control_panel'):
                    for row in self.image_control_panel.control_rows.values():
                        row.display_checkbox.setChecked(False)
    
    # === 组件管理方法（从原sidebar_panel迁移） ===
    
    def add_component_tab(self, component_data: Dict):
        """添加组件标签页"""
        component_id = component_data.get('id')
        component_type = component_data.get('type', 'unknown')
        
        # 创建标签页
        tab_widget = QWidget()
        tab_layout = QVBoxLayout(tab_widget)
        
        # 添加属性表格
        table = self.create_property_table(component_data)
        tab_layout.addWidget(table)
        
        # 添加删除按钮
        delete_button = self.create_styled_button(f"{Icons.DELETE} 删除此元件", "delete")
        delete_button.clicked.connect(lambda: self._delete_component_by_id(component_id))
        tab_layout.addWidget(delete_button)
        
        tab_layout.addStretch()
        
        # 添加标签页
        emoji = ComponentNames.COMPONENT_TYPE_ICONS.get(component_type, "📦")
        # 使用标签页索引+1作为显示编号（从1开始计数）
        display_number = self.components_tabs.count() + 1
        tab_name = f"{display_number}-{emoji}"
        index = self.components_tabs.addTab(tab_widget, tab_name)
        
        # 记录映射
        if component_id:
            self.component_id_to_tab_index[str(component_id)] = index
        
        return index
    
    def select_component_tab(self, component_id: str):
        """选择组件标签页"""
        component_id = str(component_id)
        if component_id in self.component_id_to_tab_index:
            tab_index = self.component_id_to_tab_index[component_id]
            self.components_tabs.setCurrentIndex(tab_index)
            return True
        return False
    
    def _delete_component_by_id(self, component_id: str):
        """删除组件"""
        if hasattr(self.main_window, 'data_sync'):
            try:
                self.main_window.data_sync.handle_component_delete(component_id)
                print(f"[控制面板] 删除组件: {component_id}")
            except Exception as e:
                print(f"[控制面板] 删除失败: {e}")
    
    # === 兼容性方法 ===
    
    def update_components_list(self):
        """更新组件列表（兼容性方法）"""
        if hasattr(self.main_window, 'data_sync'):
            try:
                components = self.main_window.data_sync.get_all_components()
                self._refresh_component_tabs(components)
            except Exception as e:
                print(f"[控制面板] 更新组件列表失败: {e}")
    
    def update_sensor_list(self):
        """更新传感器列表（兼容性方法）"""
        print("[控制面板] 更新传感器列表")
    
    def _refresh_component_tabs(self, components):
        """刷新组件标签页"""
        self.components_tabs.clear()
        self.component_id_to_tab_index.clear()
        
        for component_data in components:
            self.add_component_tab(component_data)
    
    def append_output(self, text: str):
        """添加输出文本"""
        if hasattr(self, 'console_output'):
            self.console_output.append(text)
    
    def _on_tab_changed(self, index: int):
        """处理标签页切换事件"""
        if index >= 0:  # 有效的标签页索引
            # 查找对应的组件ID
            component_id = None
            for comp_id, tab_index in self.component_id_to_tab_index.items():
                if tab_index == index:
                    component_id = comp_id
                    break
            
            # 检查是否已经是当前选中的组件，避免重复触发
            if component_id and hasattr(self.main_window, 'data_sync'):
                current_selected = self.main_window.data_sync.get_selected_component()
                if current_selected != component_id:
                    print(f"[控制面板] 标签页切换触发选择: {component_id}")
                    self.main_window.data_sync.handle_component_selection(component_id)
                else:
                    print(f"[控制面板] 标签页切换 - 组件 {component_id} 已选中，跳过重复操作")
    
    def _on_property_changed(self, table: QTableWidget, component_id: str, row: int, col: int):
        """处理属性表格修改事件"""
        if col != 1:  # 只处理值列的修改
            return
        
        try:
            # 获取修改的属性名和新值
            property_name = table.item(row, 0).text()
            new_value_text = table.item(row, 1).text()
            
            print(f"[控制面板] 属性修改: {component_id} - {property_name} = {new_value_text}")
            
            # 根据属性类型解析新值
            updates = {}
            if property_name == "功率":
                try:
                    new_power = float(new_value_text)
                    updates['power'] = new_power
                except ValueError:
                    print(f"[控制面板] 功率值格式错误: {new_value_text}")
                    return
            elif property_name == "散热温度":
                try:
                    # 处理带K单位的输入
                    temp_text = new_value_text.replace('K', '').strip()
                    new_cooling_temp = float(temp_text)
                    updates['cooling_temperature'] = new_cooling_temp
                except ValueError:
                    print(f"[控制面板] 散热温度值格式错误: {new_value_text}")
                    return
            
            # 通过数据同步器更新组件
            if updates and hasattr(self.main_window, 'data_sync'):
                self.main_window.data_sync.handle_component_update(component_id, updates)
                print(f"[控制面板] 属性更新完成: {updates}")
                
        except Exception as e:
            print(f"[控制面板] 属性修改处理失败: {e}")


class ImageControlPanel(QWidget):
    """图像控制面板 - 简化版本"""
    
    compute_requested = pyqtSignal(str)
    display_changed = pyqtSignal(str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
    
    def setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        
        # 图像控制行
        image_types = [
            
            ("temperature", "温度场仿真"),
            ("sdf", "SDF场"),
            ("pod_temperature", "温度场预测"),
            ("voronoi", "泰森多边形"),
            ("pod_reconstruction", "温度场反演")
        ]
        
        self.control_rows = {}
        for img_type, display_name in image_types:
            row = ImageControlRow(img_type, display_name)
            row.compute_requested.connect(self.compute_requested.emit)
            row.display_toggled.connect(self._handle_display_toggle)
            
            self.control_rows[img_type] = row
            layout.addWidget(row)
    
    def _handle_display_toggle(self, image_type: str, checked: bool):
        """处理显示切换"""
        if checked:
            # 清除其他选择
            for other_type, row in self.control_rows.items():
                if other_type != image_type:
                    row.display_checkbox.setChecked(False)
            
            self.display_changed.emit(image_type)
        else:
            self.display_changed.emit("")  # 清除显示


class ImageControlRow(QWidget):
    """图像控制行 - 简化版本"""
    
    compute_requested = pyqtSignal(str)
    display_toggled = pyqtSignal(str, bool)
    
    def __init__(self, image_type: str, display_name: str, parent=None):
        super().__init__(parent)
        self.image_type = image_type
        self.display_name = display_name
        self.setup_ui()
    
    def setup_ui(self):
        """设置UI"""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 2, 5, 2)
        
        # 计算按钮
        self.compute_button = QPushButton(f"🔄 {self.display_name}")
        self.compute_button.setMinimumWidth(120)
        self.compute_button.clicked.connect(lambda: self.compute_requested.emit(self.image_type))
        
        # 显示勾选框
        self.display_checkbox = QCheckBox(f"显示{self.display_name}")
        self.display_checkbox.toggled.connect(
            lambda checked: self.display_toggled.emit(self.image_type, checked)
        )
        
        layout.addWidget(self.compute_button)
        layout.addWidget(self.display_checkbox)
        layout.addStretch()



