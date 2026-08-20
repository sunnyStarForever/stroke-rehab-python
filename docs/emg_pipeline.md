# Python 肌电采集与 CPU1 部署

Python 应用层统一管理 EMG 的关闭/真实采集状态、BLE 或串口采集、原始数据组块、RPMsg v2 通信、CPU1 特征返回、运行状态和训练录制。肌电未启用时不创建采集数据；启用后只允许真实硬件链路。原 C++ 代码中的协议约束被保留，但不再要求 C++ 管理主流程。

## 实时数据路径

```text
ESP32
  ├─ BLE GATT notify (204 bytes)
  └─ RFCOMM/serial: EMG,<seq>,<ch0>,<ch1>
                 │
                 v
        Python validation + sequence diagnostics
                 │  25 samples/chunk by default
                 v
             RPMsg v1 raw packet
                 │
                 v
          CPU1 feature extraction
                  │  RPMsg v1 feature packet
                 v
       Python UI/status/CSV/session summary
```

主要实现位于 `rehab_engine/emg.py`，录制逻辑位于 `rehab_engine/recorder.py`。

## BLE GATT

`bluez` 后端通过 Bleak 连接固件服务，并保持原握手顺序：

1. 订阅 status 与 data notify。
2. 向 command characteristic 写入 `START_EMG`。
3. 只有收到 `EMG_START_OK` 后才接受数据流。
4. 停止时发送 `STOP_EMG`，等待 `EMG_STOP_OK`，随后取消订阅并断开。

数据 notify 必须严格为 204 字节：4 字节 uint32 packet sequence，随后是 25 组双通道 int32。Python 会重建每个样本的主机时间戳，并记录丢包、重复包、乱序包及 uint32 回绕。

### CH579 + ADS1292 + ICM20948 设备

设置页选择“CH579 + ADS1292（仅 EMG1）”后，BlueZ 后端使用另一套 GATT 协议：

- 数据特征：`0000ffe4-0000-1000-8000-00805f9b34fb`
- 控制特征：`0000ffe1-0000-1000-8000-00805f9b34fb`
- 启动命令：ASCII `1`
- 停止命令：ASCII `2`
- 数据按字节流缓存并重组为 `AA AA` 开头的 26 字节帧
- 帧内六轴 IMU 为大端 int16；EMG1/EMG2 为大端有符号 24 位整数
- 康复肌电链路只保留 EMG1，EMG2 不发送到 RPMsg
- `emg_raw.csv` 保留完整 24 位 EMG1；发送 CPU1 前默认右移 8 位，转换到 RPMsg int16 动态范围

“记录六轴 IMU”关闭时，IMU 字段解析后丢弃；开启时追加写入 `emg_raw.csv` 的
`gyro_*`、`accel_*` 和 `device_trailer_hex` 列。当前设备固件仍会在 BLE 空口发送完整帧，
该选项不改变固件传输内容。帧尾最后六个字节因示例协议未说明，暂以十六进制原样保存。

CH579、BlueZ 和单通道 EMG1 现在是默认配置。BLE 启动会等待真实 GATT 连接、启动命令写入成功，
并收到第一帧可解析数据，而不是只确认后台线程创建。CPU1 RPMsg 可用时继续由 CPU1 计算特征；RPMsg 不可用或运行中断开时，
默认自动切换到 Python 本机特征计算。默认 `strict_real_mode: false`，所以 BLE 未连接会明确显示肌电
链路失败，但不会阻止相机、骨骼和训练主流程启动。

## 无相机独立调试

训练页提供“仅调试肌电”按钮。该模式直接启动 `EmgManager`，不会打开 RGB/Depth 相机、
姿态模型或评分服务；肌电面板直接读取 EMG 运行状态和最新特征，因此即使相机缺失或启动失败，
也能验证 BLE 连接、CH579 启停命令、EMG1 波形和本地特征计算。再次点击按钮会发送停止命令并
释放 BLE 连接。独立调试运行时完整采集按钮会被禁用，必须先停止肌电调试才能开始正式训练，
避免两个生命周期同时占用同一设备。

## 串口 / RFCOMM

`serial` 后端使用 pyserial 打开 `serial_device`，按行解析：

```text
EMG,<uint32 seq>,<int32 ch0>,<int32 ch1>
```

超过 512 字节的异常行会被清空；字段错误会累计 `parse_errors`；通道值限制到 int32 范围。状态中同时报告根据接收时间估算的采样率。BLE 与串口解析完成后进入同一个原始样本组块与 RPMsg 路径。

## RPMsg v1

Python 在 Linux 上通过 rpmsg-char 创建 endpoint，并严格匹配 CPU1 固件 `emg_protocol.h` 的 v1 小端协议：32 字节公共头、固定结构 CONFIG/RAW_CHUNK/FEATURE/HEARTBEAT/ERROR 包以及 int16 原始采样。endpoint 打开后，Python 先发送 CONFIG；只有收到带 `CFG1` 标志的 HEARTBEAT 确认后才发送原始数据。CPU1 ERROR 包会显示具体错误码、detail 和消息。`local_feature_fallback: true` 时，RPMsg 不可用不会阻断真实 BLE 采集；需要强制依赖 CPU1 时可关闭本机回退并启用 `strict_real_mode: true`。

CPU1/remoteproc 必须先启动，并生成配置中的控制与数据设备，例如：

```yaml
rpmsg_ctrl_device: "/dev/rpmsg_ctrl0"
rpmsg_data_device: "/dev/rpmsg0"
rpmsg_endpoint_name: "emg_rpmsg"
rpmsg_config_timeout_ms: 1500
```

## 配置示例

BLE：

```yaml
enabled: true
capture_backend: "bluez"
ble_address: ""
strict_real_mode: true
```

CH579（仅 EMG1，可选记录 IMU）：

```yaml
enabled: true
capture_backend: "bluez"
ble_device_profile: "ch579_ads1292"
ble_address: "设备 MAC 地址"
ble_imu_enabled: true
ch579_emg_shift_bits: 8
local_feature_fallback: true
sample_rate_hz: 1000
channel_count: 1
strict_real_mode: false
```

串口 / 已绑定 RFCOMM：

```yaml
enabled: true
capture_backend: "serial"
serial_device: "/dev/rfcomm0"
serial_baud_rate: 460800
strict_real_mode: true
```

完整参数见 `configs/emg.yaml`。环境变量 `STROKE_EMG_ENABLED`、`STROKE_EMG_CAPTURE_BACKEND`、`STROKE_EMG_SERIAL_DEVICE`、`STROKE_EMG_BLE_ADDRESS`、`STROKE_EMG_LOCAL_FALLBACK` 和 `STROKE_EMG_STRICT_REAL` 可覆盖常用部署项。

## 验证

协议与生命周期回归：

```bash
python test_emg.py
```

目标板仍需用真实设备验收 BLE 握手、串口波特率、持续丢包统计、remoteproc/rpmsg endpoint、CPU1 特征数值及反复启停。桌面测试使用可控伪设备验证逻辑合同，不等同于蓝牙射频和板端链路已验证。
