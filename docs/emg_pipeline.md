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

已保存 MAC 地址也会在每次启动时先主动扫描并解析成 BlueZ 设备对象，不依赖板子重启前的设备缓存。
默认目标扫描窗口为 `ble_target_scan_seconds: 8`。连接后默认等待
`ble_gatt_settle_ms: 1000` 再订阅 FFE4，与设备示例程序的连接时序保持一致。启动总超时会自动覆盖
“目标扫描 + GATT 稳定等待 + 首帧等待”，因此旧用户配置中的 15 秒不会提前截断完整握手。

## 无相机独立调试

训练页提供“仅调试肌电”按钮。该模式直接启动 `EmgManager`，不会打开 RGB/Depth 相机、
姿态模型或评分服务；肌电面板直接读取 EMG 运行状态和最新特征，因此即使相机缺失或启动失败，
也能验证 BLE 连接、CH579 启停命令、EMG1 波形和本地特征计算。再次点击按钮会发送停止命令并
释放 BLE 连接。独立调试运行时完整采集按钮会被禁用，必须先停止肌电调试才能开始正式训练，
避免两个生命周期同时占用同一设备。

## 原始波形显示

训练页的嵌入式波形显示设备实际上传的原始 EMG 样本，而不是 RMS 特征趋势。`EmgManager`
在线程安全的环形缓冲区中按时间戳保留最近样本。原始波形与特征曲线共用
`plot_window_seconds`，默认 20 秒，可在设置页调整为 1–120 秒；窗口以前的数据会被淘汰。
为避免长时间窗口拖慢飞腾派绘图，传给 UI 前使用峰谷保留降采样，默认最多 1200 个绘制点，
但横轴仍表示完整的时间窗口。
CH579 的 CSV 继续保存未缩放的 24 位 EMG1；CPU0 波形显示同样保留设备原始
24 位精度，只有发送 CPU1 的特征链（组块）使用 `ch579_emg_shift_bits`
右移后的 int16 值。曲线以零为基线，并按当前窗口 98% 幅值自适应缩放，因此
波形面板对不同位深都能归一化显示。

### Linux 侧肌电滤波与阈值

CH579 默认在 Linux 侧为每台设备维护独立的状态滤波器：先用 10 Hz 高通消除电极直流偏置和
缓慢基线漂移，再用 Q=30 的 50 Hz 陷波抑制工频干扰。滤波在 24 位域完成，之后才按
`ch579_emg_shift_bits` 右移并发送给 CPU1；因此原始 CSV 永远不受滤波、缩放或显示选项影响。
滤波器会采用实际估算采样率，并只在采样率变化达到 25% 时更新系数，避免 BLE 速率小幅波动造成
频繁重置。

设置页的“波形显示滤波后信号”决定训练页和放大窗口显示原始信号还是滤波后信号，修改后在下一次
训练或肌电独立调试生效。特征计算默认始终使用滤波信号。`noise_threshold` 与
`active_threshold` 同样在设置页可调，二者均使用“滤波后再右移”的 int16 数值域，且激活阈值
不得低于噪声阈值。

2026-08-20 飞腾派实测记录中，静息设备的 25 点窗口 RMS 为约 3.9–9.2，明显活动设备为约
956–2709。默认值因此从 15/800 调整为噪声 12、激活 600。该数据没有临床动作标签，默认值只用于
建立安全的初始分界；不同患者、电极位置和皮肤阻抗仍应在设置页按静息与主动收缩实测结果校准。

## 多设备肌电

设置页可以把“需要连接的肌电设备数量”设为 1–4 台。每个槽位必须填写佩戴部位并选择唯一的
BLE 地址；扫描完成后，空槽位会按扫描结果自动填入不同设备，用户仍可手动调整。旧版仅含
`ble_address` 的配置会自动迁移到第一个设备槽位。

运行时使用以下结构：

```text
MultiEmgManager
  ├─ EmgManager(device_id, placement, address) → BLE/特征/波形/状态
  ├─ EmgManager(device_id, placement, address) → BLE/特征/波形/状态
  └─ 聚合层 → 多部位 UI、训练融合与录制
```

各 BLE 链路在飞腾派上按顺序完成首帧握手（默认间隔 800 ms），随后并发采集并独立维护波形缓冲和
丢包状态。这样可以避免多条 GATT 链路同时协商时某一台 CH579 首帧超时。界面按佩戴部位显示波形、RMS 和疲劳指标，
状态区区分全部连接、部分连接和未连接。默认非严格模式下，只要至少一台连接成功即可继续独立调试，
未连接部位会明确标记；严格模式要求全部设备成功。

当前 CPU1 固件只有一个 RPMsg v1 endpoint，因此多设备时自动使用 Python 本机特征计算；单设备仍保留
原来的 RPMsg 优先逻辑。动作录制时每台设备分别写入
`emg_devices/<序号_部位>/emg_raw.csv`、`emg_features.csv` 和 `emg_summary.json`，动作目录根部同时生成
`emg_devices.json` 与聚合后的 `emg_summary.json`，现有训练报告仍可读取。

跨设备目前按主机接收时间近似对齐。BlueZ/Bleak 可维护多个 GATT 客户端，但实际稳定数量仍受蓝牙
适配器、连接间隔、每台设备通知速率和现场射频环境限制，因此部署上限设为 4 台，并建议实际佩戴测试
逐步从 2 台增加到 4 台。若以后需要精确比较多个肌群的激活先后，固件协议还需增加设备时钟时间戳或
同步触发机制。

CH579 的 26 字节帧没有设备序号、设备时间戳或校验码。应用可以报告帧头重同步时丢弃的字节，并保证
已解析样本的主机时间戳严格递增；但如果空口完整丢失了一个恰好 26 字节的合法帧，接收端无法仅靠现有
协议证明该事件。需要严格丢帧检测时，应在固件帧中增加滚动序号和 CRC。

## 串口 / RFCOMM

`serial` 后端使用 pyserial 打开 `serial_device`，按行解析：

```text
EMG,<uint32 seq>,<int32 ch0>,<int32 ch1>
```

超过 512 字节的异常行会被清空；字段错误会累计 `parse_errors`；通道值限制到 int32 范围。状态中同时报告根据接收时间估算的采样率。BLE 与串口解析完成后进入同一个原始样本组块与 RPMsg 路径。

## 实际采样率估算

真实 CH579/ESP32 设备采样率并不恒定，因此应用不依赖固定的 `sample_rate_hz` 配置：

- `BleGattCapture` 与 `SerialEmgCapture` 各自按 **1 秒滑窗**统计解码后的样本数，
  得到 `estimated_sample_rate_hz`。BLE 按整包（突发）到达，但统计的是解码后的
  样本数量而非到达包数，因此突发到达不会虚高采样率。
- 帧内多样本的时间戳反推、以及发送 CPU1 的 RAW_CHUNK 包头采样率，都**优先使用
  估算值**；在前 1 秒窗口尚未累积出估算值之前，才回退到配置的 `sample_rate_hz`
  默认值（默认 1000）。当估算率变化或 BLE 突发重叠时，解析器还会跨通知单调化时间戳，避免
  CSV 和波形时间轴倒退。运行状态（`estimated_sample_rate_hz`）报告当前激活后端的估算值。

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
device_count: 2
devices:
  - device_id: "emg_1"
    placement: "左前臂"
    ble_address: "第一台设备 MAC 地址"
    enabled: true
  - device_id: "emg_2"
    placement: "右小腿"
    ble_address: "第二台设备 MAC 地址"
    enabled: true
# 向后兼容字段，会自动同步为第一台设备地址
ble_address: "第一台设备 MAC 地址"
ble_imu_enabled: true
ble_target_scan_seconds: 8
ble_gatt_settle_ms: 1000
ch579_emg_shift_bits: 8
signal_filter_enabled: true
waveform_show_filtered: true
filter_highpass_hz: 10.0
filter_notch_hz: 50.0
filter_notch_q: 30.0
noise_threshold: 12.0
active_threshold: 600.0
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
