"""
Settings page — device configuration and system preferences.
Replaces app/dialogs/DeviceSettingsDialog.cpp + RecordingSettingsDialog.cpp.
"""

import copy
import threading

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QLabel,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal

from qfluentwidgets import (
    CardWidget, SimpleCardWidget, ScrollArea,
    PrimaryPushButton, PushButton,
    TitleLabel, SubtitleLabel, BodyLabel, StrongBodyLabel, CaptionLabel,
    ComboBox, EditableComboBox, LineEdit, SwitchButton, InfoBar, InfoBarPosition,
    SpinBox,
)

from rehab_engine._stub import EmgDeviceConfig, PipelineConfig
from rehab_engine.config_loader import save_pipeline_config
from rehab_engine.course import CourseRepository
from rehab_engine.diagnostics import run_diagnostics
from rehab_engine.emg import EmgBluetoothScanner
from ..theme import COLORS, PAGE_STYLE, pill_style


_DEVICE_ITEMS = ["/dev/video0", "/dev/video1", "/dev/video2"]
_RGB_FORMATS = ["MJPG", "YUYV"]
_RESOLUTIONS = ["640x480", "1280x720", "1920x1080"]
_DEPTH_RESOLUTIONS = ["640x480", "320x240", "1280x720"]
# RGB and depth are intentionally locked to the synchronized 30 FPS profile.
# If hardware cannot sustain it, the runtime reports the measured rate instead
# of substituting mock frames.
_FPS_VALUES = ["30"]
_EMG_BACKENDS = ["bluez", "serial"]
_EMG_PROFILE_LABELS = {
    "原 ESP32 双通道协议": "esp32_emg",
    "CH579 + ADS1292（仅 EMG1）": "ch579_ads1292",
}
_EMG_PROFILE_VALUES = {value: label for label, value in _EMG_PROFILE_LABELS.items()}
_REPORT_RENDER_LABELS = {
    "内置浏览器（效果最佳，资源占用较高）": "webengine",
    "系统浏览器打开完整报告（软件内更轻量）": "external",
    "轻量富文本（资源最低，图表显示有限）": "text",
}
_REPORT_RENDER_VALUES = {value: label for label, value in _REPORT_RENDER_LABELS.items()}


class SettingsPage(ScrollArea):
    """Device and system settings."""

    course_changed = pyqtSignal(str)
    debug_changed = pyqtSignal(bool)
    theme_changed = pyqtSignal(str)
    settings_applied = pyqtSignal(str)
    ble_scan_finished = pyqtSignal(object)
    diagnostics_finished = pyqtSignal(object)
    log_requested = pyqtSignal()
    performance_requested = pyqtSignal()

    def __init__(self, config: PipelineConfig, parent=None):
        super().__init__(parent)
        self._config = config
        self._course_repo = CourseRepository()
        self._course_repo.load()
        self._ble_devices = {}

        self._init_ui()
        self.ble_scan_finished.connect(self._finish_ble_scan)
        self.diagnostics_finished.connect(self._finish_device_test)
        self._load_config()

    def _init_ui(self):
        self.setObjectName("settingsPage")
        self.setStyleSheet(PAGE_STYLE)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        w = QWidget(self)
        self.setWidget(w)
        root = QVBoxLayout(w)
        root.setContentsMargins(28, 20, 28, 24)
        root.setSpacing(16)

        eyebrow = QLabel("SYSTEM PREFERENCES")
        eyebrow.setObjectName("pageEyebrow")
        page_title = QLabel("设备与训练设置")
        page_title.setObjectName("pageTitle")
        page_hint = QLabel("配置采集设备、训练课程和肌电链路；修改将在下一次训练时生效")
        page_hint.setObjectName("pageSubtitle")
        root.addWidget(eyebrow)
        root.addWidget(page_title)
        root.addWidget(page_hint)

        # --- Camera settings ---
        cam_card = CardWidget(w)
        cam_layout = QVBoxLayout(cam_card)
        cam_layout.setContentsMargins(22, 18, 22, 20)
        cam_layout.setSpacing(14)
        cam_title = QLabel("相机与深度采集")
        cam_title.setObjectName("sectionTitle")
        cam_hint = QLabel("设置 RGB 与深度相机参数，建议两路帧率保持一致")
        cam_hint.setObjectName("sectionHint")
        cam_layout.addWidget(cam_title)
        cam_layout.addWidget(cam_hint)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(3, 2)

        self._rgb_device = EditableComboBox()
        self._rgb_device.addItems(_DEVICE_ITEMS)
        self._rgb_format = ComboBox()
        self._rgb_format.addItems(_RGB_FORMATS)
        self._rgb_resolution = ComboBox()
        self._rgb_resolution.addItems(_RESOLUTIONS)
        self._rgb_fps = ComboBox()
        self._rgb_fps.addItems(_FPS_VALUES)

        grid.addWidget(BodyLabel("彩色相机设备"), 0, 0)
        grid.addWidget(self._rgb_device, 0, 1)
        grid.addWidget(BodyLabel("格式"), 0, 2)
        grid.addWidget(self._rgb_format, 0, 3)
        grid.addWidget(BodyLabel("分辨率"), 1, 0)
        grid.addWidget(self._rgb_resolution, 1, 1)
        grid.addWidget(BodyLabel("帧率"), 1, 2)
        grid.addWidget(self._rgb_fps, 1, 3)
        cam_layout.addLayout(grid)

        depth_grid = QGridLayout()
        depth_grid.setHorizontalSpacing(14)
        depth_grid.setVerticalSpacing(10)
        depth_grid.setColumnStretch(1, 3)
        self._depth_device = LineEdit()
        self._depth_device.setPlaceholderText("OpenNI2 设备 URI（留空为自动检测）")
        self._depth_resolution = ComboBox()
        self._depth_resolution.addItems(_DEPTH_RESOLUTIONS)
        self._depth_fps = ComboBox()
        self._depth_fps.addItems(_FPS_VALUES)
        self._hw_d2c = SwitchButton("硬件 D2C 对齐")
        self._hw_d2c.setChecked(True)

        depth_grid.addWidget(BodyLabel("深度设备"), 0, 0)
        depth_grid.addWidget(self._depth_device, 0, 1)
        depth_grid.addWidget(BodyLabel("分辨率"), 0, 2)
        depth_grid.addWidget(self._depth_resolution, 0, 3)
        depth_grid.addWidget(BodyLabel("帧率"), 1, 0)
        depth_grid.addWidget(self._depth_fps, 1, 1)
        depth_grid.addWidget(self._hw_d2c, 1, 3)
        cam_layout.addLayout(depth_grid)

        root.addWidget(cam_card)

        # --- Course selection ---
        course_card = CardWidget(w)
        course_layout = QVBoxLayout(course_card)
        course_layout.setContentsMargins(22, 18, 22, 20)
        course_layout.setSpacing(10)
        course_title = QLabel("默认训练课程")
        course_title.setObjectName("sectionTitle")
        course_layout.addWidget(course_title)

        self._course_combo = ComboBox()
        self._course_ids = []
        for course in self._course_repo.courses:
            self._course_ids.append(course.course_id)
            self._course_combo.addItem(
                f"{course.course_name} ({course.estimated_minutes}分钟)")

        course_grid = QGridLayout()
        course_grid.setHorizontalSpacing(14)
        self._theme_combo = ComboBox()
        self._theme_combo.addItems(["浅色", "深色"])
        self._patient_name = LineEdit()
        self._patient_id = LineEdit()
        self._patient_id.setPlaceholderText("P0001")
        self._patient_gender = ComboBox()
        self._patient_gender.addItems(["", "男", "女", "其他"])
        self._patient_age = SpinBox()
        self._patient_age.setRange(0, 120)
        self._patient_age.setSpecialValueText("未填写")
        self._patient_diagnosis = LineEdit()
        self._patient_diagnosis.setPlaceholderText("例如：卒中后上肢康复")
        self._patient_name.setPlaceholderText("可选，用于区分训练报告")
        self._debug_switch = SwitchButton("显示性能调试信息")
        course_grid.addWidget(BodyLabel("训练对象"), 0, 0)
        course_grid.addWidget(self._patient_name, 0, 1)
        course_grid.addWidget(BodyLabel("训练课程"), 1, 0)
        course_grid.addWidget(self._course_combo, 1, 1)
        course_grid.addWidget(self._debug_switch, 2, 1)
        course_grid.addWidget(BodyLabel("界面主题"), 7, 0)
        course_grid.addWidget(self._theme_combo, 7, 1)
        self._report_render_combo = ComboBox()
        self._report_render_combo.addItems(list(_REPORT_RENDER_LABELS))
        course_grid.addWidget(BodyLabel("报告显示方式"), 8, 0)
        course_grid.addWidget(self._report_render_combo, 8, 1)
        course_grid.setColumnStretch(1, 1)
        course_grid.addWidget(BodyLabel("患者编号"), 3, 0)
        course_grid.addWidget(self._patient_id, 3, 1)
        course_grid.addWidget(BodyLabel("性别"), 4, 0)
        course_grid.addWidget(self._patient_gender, 4, 1)
        course_grid.addWidget(BodyLabel("年龄"), 5, 0)
        course_grid.addWidget(self._patient_age, 5, 1)
        course_grid.addWidget(BodyLabel("诊断/训练说明"), 6, 0)
        course_grid.addWidget(self._patient_diagnosis, 6, 1)
        course_layout.addLayout(course_grid)

        course_info = CaptionLabel(
            "训练课程定义了动作序列、目标次数和休息时间。"
            "切换课程后需要重新开始训练。")
        course_info.setWordWrap(True)
        course_info.setStyleSheet(f"color:{COLORS['muted']};")
        course_layout.addWidget(course_info)
        root.addWidget(course_card)

        # --- EMG settings ---
        emg_card = CardWidget(w)
        emg_layout = QVBoxLayout(emg_card)
        emg_layout.setContentsMargins(22, 18, 22, 20)
        emg_layout.setSpacing(12)
        emg_title = QLabel("肌电采集")
        emg_title.setObjectName("sectionTitle")
        emg_hint = QLabel("选择采集模式并配置设备链路；不使用肌电时可保持关闭")
        emg_hint.setObjectName("sectionHint")
        emg_layout.addWidget(emg_title)
        emg_layout.addWidget(emg_hint)

        emg_row1 = QHBoxLayout()
        self._emg_enabled = SwitchButton()
        self._emg_enabled.setText("启用肌电")
        self._emg_backend = ComboBox()
        self._emg_backend.addItems(_EMG_BACKENDS)
        self._emg_serial = LineEdit()
        self._emg_serial.setText("/dev/rfcomm0")
        emg_row1.addWidget(self._emg_enabled)
        emg_row1.addWidget(BodyLabel("启用肌电"))
        emg_row1.addWidget(BodyLabel("后端"))
        emg_row1.addWidget(self._emg_backend)
        emg_row1.addWidget(BodyLabel("串口"))
        emg_row1.addWidget(self._emg_serial, 1)
        emg_layout.addLayout(emg_row1)

        emg_profile_row = QHBoxLayout()
        self._emg_profile = ComboBox()
        self._emg_profile.addItems(list(_EMG_PROFILE_LABELS))
        self._emg_sample_rate = SpinBox()
        self._emg_sample_rate.setRange(1, 5000)
        self._emg_sample_rate.setSuffix(" Hz")
        self._emg_shift_bits = SpinBox()
        self._emg_shift_bits.setRange(0, 23)
        self._emg_shift_bits.setSuffix(" bit")
        self._emg_shift_bits.setToolTip("CH579 原始 24 位 EMG1 发送到 CPU1 前的算术右移位数")
        self._emg_plot_window = SpinBox()
        self._emg_plot_window.setRange(1, 120)
        self._emg_plot_window.setSuffix(" 秒")
        self._emg_plot_window.setToolTip("原始肌电波形和特征曲线只保留最近这段时间")
        self._emg_keep_imu = SwitchButton()
        self._emg_keep_imu.setText("记录六轴 IMU")
        emg_profile_row.addWidget(BodyLabel("设备协议"))
        emg_profile_row.addWidget(self._emg_profile, 1)
        emg_profile_row.addWidget(BodyLabel("采样率"))
        emg_profile_row.addWidget(self._emg_sample_rate)
        emg_profile_row.addWidget(BodyLabel("缩放"))
        emg_profile_row.addWidget(self._emg_shift_bits)
        emg_profile_row.addWidget(BodyLabel("记录 IMU"))
        emg_profile_row.addWidget(self._emg_keep_imu)
        emg_layout.addLayout(emg_profile_row)
        emg_plot_row = QHBoxLayout()
        emg_plot_row.addWidget(BodyLabel("肌电绘图时间窗口"))
        emg_plot_row.addWidget(self._emg_plot_window)
        emg_plot_row.addWidget(CaptionLabel(
            "原始波形和特征曲线仅显示该时间范围内的数据；默认 20 秒。"))
        emg_plot_row.addStretch()
        emg_layout.addLayout(emg_plot_row)
        emg_filter_row = QHBoxLayout()
        self._emg_waveform_mode = ComboBox()
        self._emg_waveform_mode.addItems(["滤波后波形", "原始波形"])
        self._emg_waveform_mode.setToolTip("只改变界面绘图；原始 CSV 始终不滤波")
        self._emg_noise_threshold = SpinBox()
        self._emg_noise_threshold.setRange(0, 32767)
        self._emg_noise_threshold.setToolTip("滤波并缩放后的 RMS 低于此值时判为静息")
        self._emg_active_threshold = SpinBox()
        self._emg_active_threshold.setRange(1, 32767)
        self._emg_active_threshold.setToolTip("滤波并缩放后的 RMS 达到此值时判为明显激活")
        emg_filter_row.addWidget(BodyLabel("波形显示"))
        emg_filter_row.addWidget(self._emg_waveform_mode)
        emg_filter_row.addWidget(BodyLabel("静息噪声阈值"))
        emg_filter_row.addWidget(self._emg_noise_threshold)
        emg_filter_row.addWidget(BodyLabel("激活阈值"))
        emg_filter_row.addWidget(self._emg_active_threshold)
        emg_filter_row.addStretch()
        emg_layout.addLayout(emg_filter_row)
        filter_hint = CaptionLabel(
            "滤波仅作用于特征计算和可选波形显示；emg_raw.csv 始终保留设备原始 24 位数据。"
            "默认采用 10 Hz 高通和 50 Hz 陷波。"
        )
        filter_hint.setWordWrap(True)
        filter_hint.setStyleSheet(f"color:{COLORS['muted']};")
        emg_layout.addWidget(filter_hint)
        imu_hint = CaptionLabel(
            "CH579 固件仍会发送完整 26 字节帧；此选项只控制上位机是否把六轴 IMU 写入 emg_raw.csv。"
        )
        imu_hint.setWordWrap(True)
        emg_layout.addWidget(imu_hint)

        emg_device_control = QHBoxLayout()
        self._emg_device_count = SpinBox()
        self._emg_device_count.setRange(1, 4)
        self._emg_device_count.setSuffix(" 台")
        self._btn_scan_ble = PushButton("扫描 BLE")
        self._btn_scan_ble.clicked.connect(self._scan_ble)
        emg_device_control.addWidget(BodyLabel("需要连接的肌电设备数量"))
        emg_device_control.addWidget(self._emg_device_count)
        emg_device_control.addStretch()
        emg_device_control.addWidget(self._btn_scan_ble)
        emg_layout.addLayout(emg_device_control)

        device_hint = CaptionLabel(
            "每台设备提供一个 EMG1 通道。请为每台设备选择不同的蓝牙地址，并填写佩戴部位；波形将按部位名称显示。"
        )
        device_hint.setWordWrap(True)
        device_hint.setStyleSheet(f"color:{COLORS['muted']};")
        emg_layout.addWidget(device_hint)

        self._emg_devices_widget = QWidget()
        self._emg_devices_layout = QVBoxLayout(self._emg_devices_widget)
        self._emg_devices_layout.setContentsMargins(0, 0, 0, 0)
        self._emg_devices_layout.setSpacing(8)
        self._emg_device_rows = []
        for index in range(4):
            row_widget = QWidget()
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            placement = LineEdit()
            placement.setPlaceholderText(f"佩戴部位，例如：左前臂")
            device = EditableComboBox()
            device.setPlaceholderText("扫描后选择 BLE 设备或填写 MAC 地址")
            row.addWidget(BodyLabel(f"设备 {index + 1}"))
            row.addWidget(placement, 1)
            row.addWidget(device, 2)
            self._emg_devices_layout.addWidget(row_widget)
            self._emg_device_rows.append((row_widget, placement, device))
        # Compatibility alias used by existing integrations and UI tests.
        self._emg_ble_device = self._emg_device_rows[0][2]
        self._emg_device_count.valueChanged.connect(self._update_emg_device_rows)
        emg_layout.addWidget(self._emg_devices_widget)

        self._advanced_toggle = SwitchButton("显示高级链路参数")
        self._advanced_toggle.setChecked(False)
        emg_layout.addWidget(self._advanced_toggle)
        self._advanced_widget = QWidget()
        emg_row2 = QHBoxLayout(self._advanced_widget)
        emg_row2.setContentsMargins(0, 0, 0, 0)
        self._emg_rpmsg_ctrl = LineEdit()
        self._emg_rpmsg_ctrl.setText("/dev/rpmsg_ctrl0")
        self._emg_rpmsg_ctrl.setPlaceholderText("RPMsg control device")
        self._emg_rpmsg_data = LineEdit()
        self._emg_rpmsg_data.setText("/dev/rpmsg0")
        self._emg_rpmsg_data.setPlaceholderText("RPMsg data device")
        self._emg_endpoint = LineEdit()
        self._emg_endpoint.setText("emg_rpmsg")
        emg_row2.addWidget(BodyLabel("RPMsg Ctrl"))
        emg_row2.addWidget(self._emg_rpmsg_ctrl, 1)
        emg_row2.addWidget(BodyLabel("Data"))
        emg_row2.addWidget(self._emg_rpmsg_data, 1)
        emg_row2.addWidget(BodyLabel("Endpoint"))
        emg_row2.addWidget(self._emg_endpoint)
        emg_layout.addWidget(self._advanced_widget)
        self._advanced_widget.setVisible(False)
        self._advanced_toggle.checkedChanged.connect(self._advanced_widget.setVisible)

        root.addWidget(emg_card)

        # --- Apply button ---
        btn_row = QHBoxLayout()
        apply_hint = QLabel("应用后不会中断当前页面，新的设备参数将在下次训练生效")
        apply_hint.setObjectName("sectionHint")
        btn_row.addWidget(apply_hint)
        btn_row.addStretch()
        self._btn_test = PushButton("测试设备")
        self._btn_test.setMinimumSize(110, 38)
        self._btn_test.clicked.connect(self._test_devices)
        btn_row.addWidget(self._btn_test)
        self._btn_logs = PushButton("运行日志")
        self._btn_logs.clicked.connect(self.log_requested)
        btn_row.addWidget(self._btn_logs)
        self._btn_performance = PushButton("性能监控")
        self._btn_performance.clicked.connect(self.performance_requested)
        btn_row.addWidget(self._btn_performance)
        self._btn_apply = PrimaryPushButton("应用设置")
        self._btn_apply.setMinimumSize(128, 38)
        self._btn_apply.clicked.connect(self._apply)
        btn_row.addWidget(self._btn_apply)
        root.addLayout(btn_row)

        root.addStretch()

    def _load_config(self):
        c = self._config
        self._rgb_device.setCurrentText(c.device.rgb_device_path or "/dev/video0")
        self._rgb_format.setCurrentText(c.device.rgb_pixel_format)
        self._rgb_resolution.setCurrentText(
            f"{c.device.rgb_width}x{c.device.rgb_height}")
        self._rgb_fps.setCurrentText(str(c.device.rgb_fps))

        self._depth_device.setText(c.device.openni_device_uri)
        self._depth_resolution.setCurrentText(
            f"{c.device.depth_width}x{c.device.depth_height}")
        self._depth_fps.setCurrentText(str(c.device.depth_fps))
        self._hw_d2c.setChecked(c.device.enable_hardware_d2c)

        self._emg_enabled.setChecked(c.emg.enabled)
        self._emg_backend.setCurrentText(c.emg.capture_backend)
        profile = str(getattr(c.emg, "ble_device_profile", "esp32_emg"))
        self._emg_profile.setCurrentText(
            _EMG_PROFILE_VALUES.get(profile, _EMG_PROFILE_VALUES["esp32_emg"])
        )
        self._emg_keep_imu.setChecked(bool(getattr(c.emg, "ble_imu_enabled", False)))
        self._emg_sample_rate.setValue(int(getattr(c.emg, "sample_rate_hz", 1000)))
        self._emg_shift_bits.setValue(int(getattr(c.emg, "ch579_emg_shift_bits", 8)))
        self._emg_plot_window.setValue(int(getattr(c.emg, "plot_window_seconds", 20)))
        self._emg_waveform_mode.setCurrentIndex(
            0 if bool(getattr(c.emg, "waveform_show_filtered", True)) else 1
        )
        self._emg_noise_threshold.setValue(
            int(round(float(getattr(c.emg, "noise_threshold", 12.0))))
        )
        self._emg_active_threshold.setValue(
            int(round(float(getattr(c.emg, "active_threshold", 600.0))))
        )
        self._emg_serial.setText(c.emg.serial_device)
        configured_devices = list(getattr(c.emg, "devices", []) or [])
        device_count = max(
            1,
            min(4, int(getattr(c.emg, "device_count", len(configured_devices) or 1))),
        )
        self._emg_device_count.setValue(device_count)
        for index, (_widget, placement, device) in enumerate(self._emg_device_rows):
            raw = configured_devices[index] if index < len(configured_devices) else None
            if isinstance(raw, dict):
                placement_text = str(raw.get("placement", f"部位 {index + 1}"))
                address = str(raw.get("ble_address", ""))
            elif raw is not None:
                placement_text = str(getattr(raw, "placement", f"部位 {index + 1}"))
                address = str(getattr(raw, "ble_address", ""))
            else:
                placement_text = f"部位 {index + 1}"
                address = c.emg.ble_address if index == 0 else ""
            placement.setText(placement_text)
            self._set_combo_text(device, address)
        self._update_emg_device_rows(device_count)
        self._emg_rpmsg_ctrl.setText(c.emg.rpmsg_ctrl_device)
        self._emg_rpmsg_data.setText(c.emg.rpmsg_data_device)
        self._emg_endpoint.setText(c.emg.rpmsg_endpoint_name)
        self._patient_name.setText(c.patient_name)
        self._patient_id.setText(c.patient_id)
        self._patient_gender.setCurrentText(c.patient_gender)
        self._patient_age.setValue(c.patient_age)
        self._patient_diagnosis.setText(c.patient_diagnosis)
        self._debug_switch.setChecked(c.ui_debug_enabled)
        self._theme_combo.setCurrentText(
            "深色" if getattr(c, "ui_theme", "light") == "dark" else "浅色")
        self._report_render_combo.setCurrentText(
            _REPORT_RENDER_VALUES.get(
                getattr(c, "report_render_mode", "webengine"),
                _REPORT_RENDER_VALUES["webengine"],
            )
        )
        if c.selected_course_id in self._course_ids:
            self._course_combo.setCurrentIndex(
                self._course_ids.index(c.selected_course_id))

    def _update_emg_device_rows(self, value=None):
        count = max(1, min(4, int(value or self._emg_device_count.value())))
        for index, (widget, _placement, _device) in enumerate(self._emg_device_rows):
            widget.setVisible(index < count)

    def _device_address(self, combo) -> str:
        selected = combo.currentText().strip()
        return str(self._ble_devices.get(selected, selected)).strip()

    @staticmethod
    def _set_combo_text(combo, value: str) -> None:
        """Restore editable combo text even before scan items are populated."""
        value = str(value or "")
        combo.setCurrentText(value)
        if combo.currentText().strip() == value.strip():
            return
        line_edit_factory = getattr(combo, "lineEdit", None)
        line_edit = line_edit_factory() if callable(line_edit_factory) else None
        if line_edit is not None:
            line_edit.setText(value)
        elif hasattr(combo, "setText"):
            combo.setText(value)

    def _configured_emg_devices(self):
        count = max(1, min(4, int(self._emg_device_count.value())))
        devices = []
        for index, (_widget, placement, combo) in enumerate(
            self._emg_device_rows[:count]
        ):
            devices.append(EmgDeviceConfig(
                device_id=f"emg_{index + 1}",
                placement=placement.text().strip() or f"部位 {index + 1}",
                ble_address=self._device_address(combo),
                enabled=True,
            ))
        return devices

    @staticmethod
    def _validate_emg_devices(devices):
        missing = [device.placement for device in devices if not device.ble_address]
        if missing:
            return f"以下部位尚未选择蓝牙设备：{'、'.join(missing)}"
        addresses = [device.ble_address.upper() for device in devices]
        if len(addresses) != len(set(addresses)):
            return "不同部位不能选择同一个蓝牙设备，请重新选择。"
        return ""

    def _apply(self):
        c = self._config

        emg_devices = self._configured_emg_devices()
        if self._emg_active_threshold.value() < self._emg_noise_threshold.value():
            InfoBar.warning(
                "肌电阈值无效",
                "激活阈值必须大于或等于静息噪声阈值。",
                duration=6000,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )
            return
        if self._emg_enabled.isChecked() and self._emg_backend.currentText() == "bluez":
            error = self._validate_emg_devices(emg_devices)
            if error:
                InfoBar.warning(
                    "肌电设备配置不完整", error, duration=6000,
                    position=InfoBarPosition.TOP_RIGHT, parent=self,
                )
                return

        c.device.rgb_device_path = self._rgb_device.currentText()
        c.device.rgb_pixel_format = self._rgb_format.currentText()
        res = self._rgb_resolution.currentText().split("x")
        if len(res) == 2:
            c.device.rgb_width = int(res[0])
            c.device.rgb_height = int(res[1])
        c.device.rgb_fps = int(self._rgb_fps.currentText())

        c.device.openni_device_uri = self._depth_device.text().strip()
        dres = self._depth_resolution.currentText().split("x")
        if len(dres) == 2:
            c.device.depth_width = int(dres[0])
            c.device.depth_height = int(dres[1])
        c.device.depth_fps = int(self._depth_fps.currentText())
        c.device.enable_hardware_d2c = self._hw_d2c.isChecked()

        c.emg.enabled = self._emg_enabled.isChecked()
        c.emg.capture_backend = self._emg_backend.currentText()
        c.emg.ble_device_profile = _EMG_PROFILE_LABELS.get(
            self._emg_profile.currentText(), "esp32_emg"
        )
        c.emg.ble_imu_enabled = self._emg_keep_imu.isChecked()
        c.emg.sample_rate_hz = self._emg_sample_rate.value()
        c.emg.ch579_emg_shift_bits = self._emg_shift_bits.value()
        c.emg.plot_window_seconds = self._emg_plot_window.value()
        c.emg.waveform_show_filtered = self._emg_waveform_mode.currentIndex() == 0
        c.emg.noise_threshold = float(self._emg_noise_threshold.value())
        c.emg.active_threshold = float(self._emg_active_threshold.value())
        if c.emg.capture_backend == "bluez" and c.emg.ble_device_profile == "ch579_ads1292":
            c.emg.channel_count = 1
        c.emg.serial_device = self._emg_serial.text().strip()
        c.emg.device_count = len(emg_devices)
        c.emg.devices = emg_devices
        c.emg.ble_address = emg_devices[0].ble_address
        c.emg.rpmsg_ctrl_device = self._emg_rpmsg_ctrl.text().strip()
        c.emg.rpmsg_data_device = self._emg_rpmsg_data.text().strip()
        c.emg.rpmsg_endpoint_name = self._emg_endpoint.text().strip()

        c.patient_name = self._patient_name.text().strip()
        c.patient_id = self._patient_id.text().strip()
        c.patient_gender = self._patient_gender.currentText().strip()
        c.patient_age = self._patient_age.value()
        c.patient_diagnosis = self._patient_diagnosis.text().strip()
        c.ui_debug_enabled = self._debug_switch.isChecked()
        c.ui_theme = "dark" if self._theme_combo.currentText() == "深色" else "light"
        c.report_render_mode = _REPORT_RENDER_LABELS.get(
            self._report_render_combo.currentText(), "webengine")
        index = self._course_combo.currentIndex()
        if 0 <= index < len(self._course_ids):
            c.selected_course_id = self._course_ids[index]

        try:
            config_path = save_pipeline_config(c)
        except OSError as exc:
            InfoBar.error("保存失败", str(exc),
                          position=InfoBarPosition.BOTTOM_RIGHT, parent=self)
            return

        self.course_changed.emit(c.selected_course_id)
        self.debug_changed.emit(c.ui_debug_enabled)
        self.theme_changed.emit(c.ui_theme)
        self.settings_applied.emit(str(config_path))
        parent = self.window()
        if hasattr(parent, "refresh_diagnostics"):
            parent.refresh_diagnostics()

        self._btn_apply.setText("已保存")
        self._btn_apply.setToolTip(f"配置已写入 {config_path.name}，下次训练生效。")
        InfoBar.success(
            "设置保存成功", f"配置已写入 {config_path.name}，下次启动采集时生效。",
            duration=3500, position=InfoBarPosition.BOTTOM_RIGHT, parent=self,
        )
        QTimer.singleShot(1800, lambda: self._btn_apply.setText("应用设置"))

    def _scan_ble(self):
        self._btn_scan_ble.setEnabled(False)
        self._btn_scan_ble.setText("扫描中…")

        def worker():
            self.ble_scan_finished.emit(EmgBluetoothScanner().scan(4))

        threading.Thread(target=worker, name="settings-ble-scan", daemon=True).start()

    def _finish_ble_scan(self, result):
        self._btn_scan_ble.setEnabled(True)
        self._btn_scan_ble.setText("扫描 BLE")
        if not result.ok:
            InfoBar.error(
                "BLE 扫描失败", result.message, duration=5000,
                position=InfoBarPosition.TOP_RIGHT, parent=self,
            )
            return
        current_values = [
            combo.currentText().strip()
            for _widget, _placement, combo in self._emg_device_rows
        ]
        self._ble_devices = {}
        for _widget, _placement, combo in self._emg_device_rows:
            combo.clear()
        labels = []
        for device in result.devices:
            label = f"{device.name or 'Unknown'} [{device.address}] ({device.rssi} dBm)"
            self._ble_devices[label] = device.address
            labels.append(label)
        for index, (_widget, _placement, combo) in enumerate(self._emg_device_rows):
            combo.addItems(labels)
            current = current_values[index]
            if current:
                self._set_combo_text(combo, current)
            elif index < len(labels) and index < self._emg_device_count.value():
                # Empty slots get distinct devices in signal-strength/name order;
                # the user can still change any assignment before applying.
                self._set_combo_text(combo, labels[index])
        if result.devices:
            self._btn_scan_ble.setToolTip(f"扫描完成：发现 {len(result.devices)} 个设备")
            InfoBar.success(
                "BLE 扫描完成", f"发现 {len(result.devices)} 个可选设备。",
                duration=3500, position=InfoBarPosition.BOTTOM_RIGHT, parent=self,
            )
        else:
            self._btn_scan_ble.setText("未发现设备")
            self._btn_scan_ble.setToolTip("请检查蓝牙适配器和设备广播状态")
            QTimer.singleShot(2500, lambda: self._btn_scan_ble.setText("扫描 BLE"))

    def _form_config_snapshot(self):
        c = copy.deepcopy(self._config)
        c.device.rgb_device_path = self._rgb_device.currentText()
        c.device.rgb_pixel_format = self._rgb_format.currentText()
        res = self._rgb_resolution.currentText().split("x")
        if len(res) == 2:
            c.device.rgb_width = int(res[0])
            c.device.rgb_height = int(res[1])
        c.device.rgb_fps = int(self._rgb_fps.currentText())
        c.device.openni_device_uri = self._depth_device.text().strip()
        dres = self._depth_resolution.currentText().split("x")
        if len(dres) == 2:
            c.device.depth_width = int(dres[0])
            c.device.depth_height = int(dres[1])
        c.device.depth_fps = int(self._depth_fps.currentText())
        c.device.enable_hardware_d2c = self._hw_d2c.isChecked()
        c.emg.enabled = self._emg_enabled.isChecked()
        c.emg.capture_backend = self._emg_backend.currentText()
        c.emg.ble_device_profile = _EMG_PROFILE_LABELS.get(
            self._emg_profile.currentText(), "esp32_emg"
        )
        c.emg.ble_imu_enabled = self._emg_keep_imu.isChecked()
        c.emg.sample_rate_hz = self._emg_sample_rate.value()
        c.emg.ch579_emg_shift_bits = self._emg_shift_bits.value()
        c.emg.plot_window_seconds = self._emg_plot_window.value()
        if c.emg.capture_backend == "bluez" and c.emg.ble_device_profile == "ch579_ads1292":
            c.emg.channel_count = 1
        c.emg.serial_device = self._emg_serial.text().strip()
        devices = self._configured_emg_devices()
        c.emg.device_count = len(devices)
        c.emg.devices = devices
        c.emg.ble_address = devices[0].ble_address
        c.ui_theme = "dark" if self._theme_combo.currentText() == "深色" else "light"
        c.report_render_mode = _REPORT_RENDER_LABELS.get(
            self._report_render_combo.currentText(), "webengine")
        return c

    def _finish_device_test(self, diagnostics):
        self._btn_test.setEnabled(True)
        self._btn_test.setText("测试设备")
        errors = diagnostics.errors()
        warnings = diagnostics.warnings()
        if errors:
            detail = "；".join(item.name for item in errors[:4])
            InfoBar.error("设备检查未通过", detail, duration=6000,
                          position=InfoBarPosition.TOP_RIGHT, parent=self)
        elif warnings:
            detail = "；".join(item.name for item in warnings[:4])
            self._btn_test.setText("检查完成（有提示）")
            self._btn_test.setToolTip(detail)
        else:
            self._btn_test.setText("检查通过")
            self._btn_test.setToolTip("相机、引擎与保存路径状态正常。")
        if not errors:
            QTimer.singleShot(2500, lambda: self._btn_test.setText("测试设备"))

    def _test_devices(self):
        """Run the same diagnostics used at startup and summarize the result."""
        self._btn_test.setEnabled(False)
        self._btn_test.setText("检测中…")
        snapshot = self._form_config_snapshot()

        def worker():
            self.diagnostics_finished.emit(run_diagnostics(snapshot))

        threading.Thread(target=worker, name="settings-device-test", daemon=True).start()
