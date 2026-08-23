import asyncio
import sys
import struct
import numpy as np
from datetime import datetime
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QVBoxLayout,
                             QHBoxLayout, QListWidget, QWidget, QLabel, QStatusBar,
                             QMessageBox, QGroupBox, QGridLayout)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QFont
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from bleak import BleakScanner, BleakClient
from bleak.backends.characteristic import BleakGATTCharacteristic

# 设置matplotlib中文字体
try:
    plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    print("未找到SimHei字体，将使用默认无衬线字体。")
    plt.rcParams["font.family"] = ["sans-serif"]
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

# --- 蓝牙配置 ---
DATA_CHAR_UUID = "0000ffe4-0000-1000-8000-00805f9b34fb"
CONTROL_CHAR_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"

DATA_DIR = "emg_imu_data"
os.makedirs(DATA_DIR, exist_ok=True)


class PlotCanvas(FigureCanvas):
    """一个可以动态更新绘图的画布。"""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.axes.grid(True, linestyle='--', alpha=0.7)
        self.fig.tight_layout()

    def update_plot(self, x_data, y_datas, title='', y_label='', labels=None, xlim=None):
        self.axes.clear()
        colors = ['r', 'g', 'b']

        if not y_datas or not x_data:
            self.axes.set_title(title)
            self.draw()
            return
        if not isinstance(y_datas[0], list):
            y_datas = [y_datas]

        if labels is None:
            labels = [None] * len(y_datas)

        for i, y_data in enumerate(y_datas):
            self.axes.plot(x_data, y_data, color=colors[i % len(colors)], label=labels[i])

        self.axes.set_title(title)
        self.axes.set_xlabel('时间 (秒)')
        self.axes.set_ylabel(y_label)

        if any(labels):
            self.axes.legend(loc='upper right')

        if xlim:
            self.axes.set_xlim(xlim)

        self.axes.grid(True, linestyle='--', alpha=0.7)
        self.fig.tight_layout()
        self.draw()


class BLEThread(QThread):
    device_discovered = pyqtSignal(object)
    scan_complete = pyqtSignal()
    connection_status = pyqtSignal(bool, str)
    data_received = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.client = None
        self.device_address = None
        self.running = False
        self.connected = False
        self._data_buffer = bytearray()

    def run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._run())

    async def _run(self):
        self.running = True
        while self.running:
            if self.device_address and not self.connected:
                await self._connect()
            await asyncio.sleep(0.1)

    async def start_scan(self):
        """扫描设备，只返回有名称的设备。"""
        self.device_discovered.emit(None)  # 清除列表的信号（可选）
        try:
            print("开始扫描 BLE 设备...")
            devices = await BleakScanner.discover(timeout=8.0, return_adv=False)
            print(f"扫描完成，发现 {len(devices)} 个设备")
            for device in devices:
                # 过滤掉名称为 None 或空字符串的设备
                if device.name and device.name.strip():
                    print(f"发现设备: {device.name} - {device.address}")
                    self.device_discovered.emit(device)
                else:
                    print(f"忽略未知设备: {device.address}")
        except Exception as e:
            print(f"扫描出错: {e}")
        finally:
            self.scan_complete.emit()

    async def _connect(self):
        print(f"尝试连接到 {self.device_address}...")
        try:
            self.client = BleakClient(self.device_address, timeout=10.0)
            await self.client.connect()
            self.connected = self.client.is_connected

            if self.connected:
                self.connection_status.emit(True, f"已连接到: {self.device_address}")
                print("连接成功。等待1秒后尝试开启通知...")
                await asyncio.sleep(1.0)

                print(f"正在为特征 {DATA_CHAR_UUID} 开启通知...")
                await self.client.start_notify(DATA_CHAR_UUID, self._notification_handler)
                print(f"已在特征 {DATA_CHAR_UUID} 上成功开启通知。")

                print(f"正在向控制特征 {CONTROL_CHAR_UUID} 发送开始指令 '1'...")
                await self.client.write_gatt_char(CONTROL_CHAR_UUID, b'1', response=True)
                print("开始指令已发送。等待数据...")

            else:
                print("连接后，is_connected 状态为 False。")
                self.connection_status.emit(False, f"连接失败")
                self.device_address = None

        except Exception as e:
            print(f"错误：连接或启动过程中发生异常: {e}")
            self.connected = False
            self.connection_status.emit(False, f"连接或启动失败: {str(e)}")
            if self.client and self.client.is_connected:
                await self.client.disconnect()
            self.client = None
            self.device_address = None

    def _notification_handler(self, sender: BleakGATTCharacteristic, data: bytearray):
        self._data_buffer.extend(data)

        while len(self._data_buffer) >= 26:
            try:
                start_index = self._data_buffer.index(b'\xaa\xaa')
            except ValueError:
                self._data_buffer.clear()
                return

            if start_index > 0:
                self._data_buffer = self._data_buffer[start_index:]

            if len(self._data_buffer) < 26:
                break

            packet = self._data_buffer[:26]

            try:
                imu_values = struct.unpack('>hhhhhh', packet[2:14])
                gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z = imu_values

                emg1 = int.from_bytes(packet[14:17], byteorder='big', signed=True)
                emg2 = int.from_bytes(packet[17:20], byteorder='big', signed=True)

                current_time = datetime.now().timestamp()

                parsed_data = {
                    'timestamp': current_time,
                    'emg': [emg1, emg2],
                    'gyro': [gyro_x, gyro_y, gyro_z],
                    'accel': [accel_x, accel_y, accel_z]
                }
                self.data_received.emit(parsed_data)

            except Exception as e:
                print(f"数据包解析错误: {e}, packet: {packet.hex()}")

            self._data_buffer = self._data_buffer[26:]

    async def disconnect(self):
        if self.client and self.client.is_connected:
            try:
                print(f"正在向控制特征 {CONTROL_CHAR_UUID} 发送停止指令 '2'...")
                await self.client.write_gatt_char(CONTROL_CHAR_UUID, b'2', response=True)
                print("停止指令已发送。")
                await self.client.stop_notify(DATA_CHAR_UUID)
                await self.client.disconnect()
            except Exception as e:
                self.connection_status.emit(False, f"断开连接时出错: {str(e)}")

        self.connected = False
        self.client = None
        self.device_address = None
        self.connection_status.emit(False, "已断开连接")

    def set_device_address(self, address):
        self.device_address = address

    def stop(self):
        self.running = False
        if self.loop.is_running():
            if self.client and self.client.is_connected:
                asyncio.run_coroutine_threadsafe(self.disconnect(), self.loop)
            self.loop.call_soon_threadsafe(self.loop.stop)


class EMG_IMU_CollectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EMG & IMU 信号采集上位机 (CH579 + ADS1292 + ICM20948)")
        self.setGeometry(100, 100, 1400, 900)

        # 数据存储
        self.timestamps = []
        self.emg1_data, self.emg2_data = [], []
        self.gyro_x_data, self.gyro_y_data, self.gyro_z_data = [], [], []
        self.accel_x_data, self.accel_y_data, self.accel_z_data = [], [], []
        self.start_time = None
        self.file = None

        # 用于计算采样率
        self.last_rate_update_time = datetime.now().timestamp()
        self.samples_since_last_update = 0

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)

        # 左侧控制面板
        self.control_panel = QWidget()
        self.control_layout = QVBoxLayout(self.control_panel)
        self.control_panel.setMaximumWidth(350)

        # 蓝牙设备组
        self.ble_group = QGroupBox("蓝牙设备")
        self.ble_layout = QVBoxLayout(self.ble_group)
        self.scan_btn = QPushButton("扫描设备")
        self.scan_btn.clicked.connect(self.start_scan)
        self.device_list = QListWidget()
        self.device_list.itemClicked.connect(self.select_device)
        self.connect_btn = QPushButton("连接")
        self.connect_btn.clicked.connect(self.connect_device)
        self.connect_btn.setEnabled(False)
        self.disconnect_btn = QPushButton("断开连接")
        self.disconnect_btn.clicked.connect(self.disconnect_device)
        self.disconnect_btn.setEnabled(False)
        self.ble_layout.addWidget(self.scan_btn)
        self.ble_layout.addWidget(self.device_list)
        self.ble_layout.addWidget(self.connect_btn)
        self.ble_layout.addWidget(self.disconnect_btn)

        # 数据采集组
        self.data_group = QGroupBox("数据采集")
        self.data_layout = QVBoxLayout(self.data_group)
        self.start_time_label = QLabel("开始时间: --")
        self.sample_count_label = QLabel("采样点数: 0")
        self.sample_rate_label = QLabel("实时采样率: 0.0 Hz")
        self.current_emg1_label = QLabel("当前EMG1: --")
        self.current_emg2_label = QLabel("当前EMG2: --")
        self.current_gyro_label = QLabel("当前陀螺仪 (X,Y,Z): --")
        self.current_accel_label = QLabel("当前加速度 (X,Y,Z): --")
        self.data_layout.addWidget(self.start_time_label)
        self.data_layout.addWidget(self.sample_count_label)
        self.data_layout.addWidget(self.sample_rate_label)
        self.data_layout.addWidget(self.current_emg1_label)
        self.data_layout.addWidget(self.current_emg2_label)
        self.data_layout.addWidget(self.current_gyro_label)
        self.data_layout.addWidget(self.current_accel_label)

        self.control_layout.addWidget(self.ble_group)
        self.control_layout.addWidget(self.data_group)
        self.control_layout.addStretch()

        # 右侧绘图面板
        self.plot_panel = QWidget()
        self.plot_layout = QGridLayout(self.plot_panel)
        self.emg1_plot = PlotCanvas(self.plot_panel)
        self.emg2_plot = PlotCanvas(self.plot_panel)
        self.gyro_plot = PlotCanvas(self.plot_panel)
        self.accel_plot = PlotCanvas(self.plot_panel)
        self.plot_layout.addWidget(self.emg1_plot, 0, 0)
        self.plot_layout.addWidget(self.emg2_plot, 0, 1)
        self.plot_layout.addWidget(self.gyro_plot, 1, 0)
        self.plot_layout.addWidget(self.accel_plot, 1, 1)

        self.main_layout.addWidget(self.control_panel)
        self.main_layout.addWidget(self.plot_panel, 1)

        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("就绪")

        self.ble_thread = BLEThread()
        self.ble_thread.device_discovered.connect(self.add_device)
        self.ble_thread.scan_complete.connect(self.scan_complete)
        self.ble_thread.connection_status.connect(self.update_connection_status)
        self.ble_thread.data_received.connect(self.process_data)
        self.ble_thread.start()

        # 降低UI刷新率以提高稳定性
        self.timer_interval = 200
        self.startTimer(self.timer_interval)

    def start_scan(self):
        self.device_list.clear()
        self.statusBar.showMessage("正在扫描蓝牙设备...")
        self.scan_btn.setEnabled(False)
        self.connect_btn.setEnabled(False)
        asyncio.run_coroutine_threadsafe(self.ble_thread.start_scan(), self.ble_thread.loop)

    def add_device(self, device):
        if device is None:
            return
        # 设备名称已经在扫描线程中过滤过，这里再次确保不为空
        if device.name and device.name.strip():
            item_text = f"{device.name} - {device.address}"
            self.device_list.addItem(item_text)

    def scan_complete(self):
        self.statusBar.showMessage(f"扫描完成，发现 {self.device_list.count()} 个设备")
        self.scan_btn.setEnabled(True)
        if self.device_list.count() == 0:
            self.statusBar.showMessage("未发现设备，请确保：1) 以管理员身份运行程序；2) 设备已开启并靠近电脑")

    def select_device(self, item):
        self.selected_device_address = item.text().split(" - ")[1]
        self.connect_btn.setEnabled(True)

    def connect_device(self):
        if hasattr(self, 'selected_device_address'):
            self.clear_data()
            self.ble_thread.set_device_address(self.selected_device_address)
            self.statusBar.showMessage(f"正在连接到 {self.selected_device_address}...")
            self.connect_btn.setEnabled(False)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(DATA_DIR, f"data_{timestamp}.csv")
            try:
                self.file = open(filename, 'w', newline='', encoding='utf-8')
                header = "timestamp,emg1,emg2,gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z\n"
                self.file.write(header)
                self.start_time = datetime.now().timestamp()
                self.last_rate_update_time = self.start_time
                self.start_time_label.setText(f"开始时间: {datetime.now().strftime('%H:%M:%S')}")
            except Exception as e:
                self.statusBar.showMessage(f"创建文件失败: {str(e)}")
                self.file = None

    def disconnect_device(self):
        self.disconnect_btn.setEnabled(False)
        asyncio.run_coroutine_threadsafe(self.ble_thread.disconnect(), self.ble_thread.loop)

    def update_connection_status(self, connected, message):
        self.statusBar.showMessage(message)
        self.disconnect_btn.setEnabled(connected)
        if not connected:
            self.connect_btn.setEnabled(True if hasattr(self, 'selected_device_address') else False)
            if self.file:
                self.file.close()
                self.file = None
                self.start_time = None
                print("连接已断开，文件已关闭。")

    @pyqtSlot(dict)
    def process_data(self, data):
        if self.start_time is None:
            return

        self.samples_since_last_update += 1

        relative_time = data['timestamp'] - self.start_time
        self.timestamps.append(relative_time)

        emg1, emg2 = data['emg']
        self.emg1_data.append(emg1)
        self.emg2_data.append(emg2)

        gyro_x, gyro_y, gyro_z = data['gyro']
        self.gyro_x_data.append(gyro_x)
        self.gyro_y_data.append(gyro_y)
        self.gyro_z_data.append(gyro_z)

        accel_x, accel_y, accel_z = data['accel']
        self.accel_x_data.append(accel_x)
        self.accel_y_data.append(accel_y)
        self.accel_z_data.append(accel_z)

        self.sample_count_label.setText(f"采样点数: {len(self.timestamps)}")
        self.current_emg1_label.setText(f"当前EMG1: {emg1}")
        self.current_emg2_label.setText(f"当前EMG2: {emg2}")
        self.current_gyro_label.setText(f"当前陀螺仪 (X,Y,Z): {gyro_x}, {gyro_y}, {gyro_z}")
        self.current_accel_label.setText(f"当前加速度 (X,Y,Z): {accel_x}, {accel_y}, {accel_z}")

        if self.file:
            line = f"{relative_time:.4f},{emg1},{emg2},{gyro_x},{gyro_y},{gyro_z},{accel_x},{accel_y},{accel_z}\n"
            self.file.write(line)

    def timerEvent(self, event):
        # 计算并显示实时采样率
        current_time = datetime.now().timestamp()
        time_elapsed = current_time - self.last_rate_update_time
        if time_elapsed > 1.0:
            sample_rate = self.samples_since_last_update / time_elapsed
            self.sample_rate_label.setText(f"实时采样率: {sample_rate:.1f} Hz")
            self.last_rate_update_time = current_time
            self.samples_since_last_update = 0

        # 更新图表
        if len(self.timestamps) > 1:
            max_time = self.timestamps[-1]
            min_time = max(0, max_time - 10)

            start_idx = np.searchsorted(self.timestamps, min_time)

            t_display = self.timestamps[start_idx:]
            xlim = (min_time, max_time if max_time > 10 else 10)

            self.emg1_plot.update_plot(t_display, self.emg1_data[start_idx:], title="EMG 信号 1", y_label="信号强度",
                                       xlim=xlim)
            self.emg2_plot.update_plot(t_display, self.emg2_data[start_idx:], title="EMG 信号 2", y_label="信号强度",
                                       xlim=xlim)

            gyro_datas = [self.gyro_x_data[start_idx:], self.gyro_y_data[start_idx:], self.gyro_z_data[start_idx:]]
            self.gyro_plot.update_plot(t_display, gyro_datas, title="陀螺仪数据", y_label="角速度 (dps)",
                                       labels=['X', 'Y', 'Z'], xlim=xlim)

            accel_datas = [self.accel_x_data[start_idx:], self.accel_y_data[start_idx:], self.accel_z_data[start_idx:]]
            self.accel_plot.update_plot(t_display, accel_datas, title="加速度计数据", y_label="加速度 (g)",
                                        labels=['X', 'Y', 'Z'], xlim=xlim)

    def clear_data(self):
        self.timestamps.clear()
        self.emg1_data.clear()
        self.emg2_data.clear()
        self.gyro_x_data.clear()
        self.gyro_y_data.clear()
        self.gyro_z_data.clear()
        self.accel_x_data.clear()
        self.accel_y_data.clear()
        self.accel_z_data.clear()

        for plot in [self.emg1_plot, self.emg2_plot, self.gyro_plot, self.accel_plot]:
            plot.axes.clear()
            plot.axes.grid(True)
            plot.draw()

        self.emg1_plot.axes.set_title("EMG 信号 1")
        self.emg2_plot.axes.set_title("EMG 信号 2")
        self.gyro_plot.axes.set_title("陀螺仪数据")
        self.accel_plot.axes.set_title("加速度计数据")
        self.emg1_plot.draw()
        self.emg2_plot.draw()
        self.gyro_plot.draw()
        self.accel_plot.draw()

    def closeEvent(self, event):
        reply = QMessageBox.question(self, '退出程序', '确定要退出吗?',
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.ble_thread.stop()
            self.ble_thread.wait()
            if self.file:
                self.file.close()
            event.accept()
        else:
            event.ignore()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EMG_IMU_CollectorApp()
    window.show()
    sys.exit(app.exec_())