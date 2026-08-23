#!/usr/bin/env python3
"""板无关的 EMG 逻辑自测工具：只查看波形与特征趋势。

复用 ``rehab_engine.emg`` 的真实逻辑（解析、组块、特征计算、波形缓冲与降采样），
用一个合成 CH579 设备代替真实 BLE 硬件喂入数据，因此在没有任何板子、蓝牙、
RPMsg/CPU1 或相机的机器（含 Windows）上也能跑通并画出波形。

用途：
  · 验证 CH579 帧解析 / 字节流重组是否正确
  · 验证 24 位原始波形能否经 EmgManager 保留并取回
  · 验证特征状态（REST/SMOOTH_FLEX/FATIGUE/TREMOR）与 RMS 趋势
  · 验证实际采样率估算是否合理

用法：
    python tools/emg_boardless_test.py                # 直接运行并弹窗绘图
    python tools/emg_boardless_test.py --seconds 6   # 采集 6 秒
    python tools/emg_boardless_test.py --headless    # 不弹窗，仅打印统计
    python tools/emg_boardless_test.py --save out.png # 保存 PNG 并退出
"""

from __future__ import annotations

import argparse
import os
import sys

# 允许从仓库任何位置运行：把项目根目录加入模块搜索路径
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 统一输出为 UTF-8，避免 Windows 控制台（GBK）打印中文乱码
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import math
import threading
import time
from typing import List, Optional

import numpy as np

from rehab_engine import EmgConfig
from rehab_engine.emg import (
    BleGattCapture,
    EmgFeatureFrame,
    EmgManager,
    EmgMuscleState,
    EmgRuntimeStatus,
)

# ---------------------------------------------------------------------------
# 合成 CH579 设备：生成看起来像真实肌电的 26 字节帧
# ---------------------------------------------------------------------------

#: 合成采样率（供波形时间轴参考；实际估算值会由串口/ BLE 侧滑窗算出）
SIM_SAMPLE_RATE_HZ = 1000


def _sint24(value: int) -> bytes:
    """把带符号整数打包成 3 字节大端（匹配 CH579 的 24 位有符号 EMG）。"""
    return int(value).to_bytes(3, byteorder="big", signed=True)


def _make_ch579_frame(emg1: int, imu_scale: int = 100) -> bytes:
    """构造一个 26 字节 CH579 帧：AA AA + 6×int16 IMU + 2×int24 EMG + 6 字节尾。

    EMG1 用 ``emg1``，EMG2 用一个固定的较小值（康复链路只用 EMG1）。
    IMU 数据为可辨识的缓慢变化序列，便于确认帧内字面偏移正确。
    """
    return (
        b"\xaa\xaa"
        + struct_pack_be6h(imu_scale)
        + _sint24(emg1)
        + _sint24(-int(emg1 * 0.2))
        + b"\x01\x02\x03\x04\x05\x06"
    )


def struct_pack_be6h(scale: int) -> bytes:
    """6 个 big-endian int16，代表 gyro_x/y/z + accel_x/y/z 的占位值。"""
    o = np.arange(6, dtype=np.int16)
    values = (o * (scale % 7 + 1)).astype(np.int16)
    return values.astype("<i2").tobytes()


class SyntheticEmgSource:
    """周期性地产生一段 24 位 EMG1 信号：基线噪声 + 周期收缩爆发。

    用这个源把波形“画出来”会看到：安静段（REST）与发力段（SMOOTH_FLEX /
    FATIGUE）交替，RMS 随发力抬升，与实际肌电疲劳趋势相似。
    """

    def __init__(self, sample_rate_hz: int = SIM_SAMPLE_RATE_HZ) -> None:
        self.sample_rate_hz = sample_rate_hz
        self._t = 0.0
        self._rng = np.random.default_rng(20260820)

    def next_sample(self) -> int:
        """返回下一个 24 位有符号位深范围内的 EMG1 采样。"""
        t = self._t
        self._t += 1.0 / self.sample_rate_hz

        # 每 2 秒一次的收缩爆发，持续约 0.8 秒
        cycle = t % 2.0
        active = cycle < 0.8
        if active:
            phase = cycle / 0.8
            envelope = math.sin(math.pi * min(1.0, phase))  # 平滑起落
            # 主收缩频率约 30 Hz 的振荡 + 谐波 + 噪声
            signal = (
                envelope * 4200.0 * math.sin(2 * math.pi * 30 * t)
                + envelope * 900.0 * math.sin(2 * math.pi * 60 * t)
                + self._rng.normal(0.0, 250.0)
            )
        else:
            signal = self._rng.normal(0.0, 90.0)

        # 夹到 24 位有符号范围，避免溢出
        value = int(round(signal))
        return max(-(1 << 23), min((1 << 23) - 1, value))


def _frames_from_source(source: SyntheticEmgSource, count: int) -> bytes:
    """把连续多个 CH579 帧拼成一个 BLE 通知负载（一包可含若干帧）。"""
    return b"".join(_make_ch579_frame(source.next_sample()) for _ in range(count))


# ---------------------------------------------------------------------------
# 伪 BLE 客户端 / 扫描器：让 BleGattCapture 以为连上了一台真实 CH579
# ---------------------------------------------------------------------------

class _FakeDevice:
    address = "AA:BB:CC:DD:EE:01"
    name = "CH579_EMG"


class _FakeScanner:
    """让 _resolve_target 直接返回伪设备，不做真实 BLE 扫描。"""

    @staticmethod
    async def discover(timeout=4.0):
        return [_FakeDevice()]

    @staticmethod
    async def find_device_by_address(address, timeout=8.0):
        return _FakeDevice()


class FakeBleClient:
    """实现 BleakClient 的最小接口，从合成源驱动 on_data 回调。"""

    def __init__(self, target, *args, **kwargs):
        self.target = target
        self.callbacks = {}
        self._source = SyntheticEmgSource()
        self._running = False
        self._thread = None
        self._stop_event = threading.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def start_notify(self, uuid, callback):
        # 数据特征（FFE4）的真实 UUID 由 BleGattCapture 传入，直接记录即可
        self.callbacks[str(uuid)] = callback
        if not hasattr(self, "_data_uuid"):
            self._data_uuid = str(uuid)

    async def stop_notify(self, uuid):
        self.callbacks.pop(str(uuid), None)

    async def write_gatt_char(self, uuid, value, response=True):
        if value == b"1":
            # 启动：先推送足够多帧让首帧握手通过，再开后台线程持续流式输出
            data_cb = self.callbacks.get(self._data_uuid)
            if data_cb:
                data_cb(1, bytearray(_frames_from_source(self._source, 4)))
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._stream_loop, name="fake-ch579-stream", daemon=True
            )
            self._thread.start()
        elif value == b"2":
            self._running = False
            self._stop_event.set()

    def _stream_loop(self):
        # 每包 6 帧，按设备采样率节奏推送（模拟 BLE 通知突发）
        data_cb = self.callbacks.get(self._data_uuid)
        while self._running and not self._stop_event.is_set():
            if data_cb:
                frames = _frames_from_source(self._source, 6)
                data_cb(2, bytearray(frames))
            time.sleep(6.0 / SIM_SAMPLE_RATE_HZ)


# ---------------------------------------------------------------------------
# 无 RPMsg 的占位客户端，避免真机 CPU1 依赖
# ---------------------------------------------------------------------------

class _NoRpmsg:
    is_connected = False
    invalid_feature_packets = 0
    protocol_errors = 0

    def set_on_feature(self, cb):
        pass

    def set_on_status(self, cb):
        pass

    def connect(self):
        return False

    def close(self):
        pass

    def send_raw_chunk(self, chunk):
        return False


# ---------------------------------------------------------------------------
# 采集与绘图
# ---------------------------------------------------------------------------

def _build_config(seconds: float) -> EmgConfig:
    config = EmgConfig(
        enabled=True,
        capture_backend="bluez",
        ble_device_profile="ch579_ads1292",
        ble_address="AA:BB:CC:DD:EE:01",
        ble_first_data_timeout_ms=3000,
        ble_startup_timeout_ms=5000,
        ble_target_scan_seconds=1,
        channel_count=1,
        sample_rate_hz=SIM_SAMPLE_RATE_HZ,
        # 关闭 RPMsg，本地特征回退（板无关）
        rpmsg_enabled=False,
        local_feature_fallback=True,
        strict_real_mode=False,
        plot_window_seconds=max(2.0, seconds),
        plot_max_points=2000,
    )
    return config


def _run(seconds: float, on_status=None, on_feature=None):
    """启动伪设备 + 真实 EmgManager，采集 ``seconds`` 秒并返回收集的数据。"""
    config = _build_config(seconds)

    manager = EmgManager(
        config,
        ble_capture=BleGattCapture(config, _FakeScanner, FakeBleClient),
        rpmsg_client=_NoRpmsg(),
    )
    sampler = _FeatureSampler()
    manager.set_on_status(on_status or sampler.on_status)
    manager.set_on_feature(on_feature or sampler.on_feature)

    if not manager.start():
        raise RuntimeError(f"EmgManager.start 失败: {manager.runtime_status().message}")

    try:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        manager.stop()

    return sampler, manager


class _FeatureSampler:
    """收集启停期间的特征快照，供绘图与统计。"""

    def __init__(self):
        self.features: List[EmgFeatureFrame] = []
        self.statuses: List[EmgRuntimeStatus] = []
        self._start = time.monotonic()

    def on_status(self, status: EmgRuntimeStatus):
        self.statuses.append(status)

    def on_feature(self, frame: EmgFeatureFrame):
        self.features.append(frame)


def _state_name(state: EmgMuscleState) -> str:
    return {
        EmgMuscleState.REST: "REST",
        EmgMuscleState.SMOOTH_FLEX: "SMOOTH_FLEX",
        EmgMuscleState.TREMOR: "TREMOR",
        EmgMuscleState.FATIGUE: "FATIGUE",
    }.get(state, str(state))


def _report(sampler: _FeatureSampler, manager: EmgManager) -> None:
    status = manager.runtime_status()
    print("=" * 60)
    print("EMG 板无关自测结果")
    print("=" * 60)
    print(f"链路状态        : {status.link_state}  ({status.message})")
    print(f"特征后端        : {status.feature_backend}")
    print(f"估算采样率      : {status.estimated_sample_rate_hz:.1f} Hz "
          f"(配置 {status.capture_backend})")
    print(f"原始样本数      : {status.raw_samples}")
    print(f"特征帧数        : {status.feature_frames}")
    print(f"解析错误        : {status.invalid_payloads}")
    print(f"丢包/重复/乱序  : "
          f"{status.dropped_packets}/{status.duplicate_packets}/{status.out_of_order_packets}")
    if sampler.features:
        last = sampler.features[-1]
        print("-- 最近特征帧 --")
        for ch in last.channels:
            print(f"  ch{ch.channel}: RMS={ch.rms:8.1f}  ZCR={ch.zcr:.3f}  "
                  f"CV={ch.cv:.3f}  fatigue={ch.fatigue_index:.2f}  state={_state_name(ch.state)}")
    # 波形统计
    waveform, duration = manager.waveform_snapshot()
    if waveform and waveform[0]:
        points = np.asarray(waveform[0], dtype=np.float64)
        print(f"-- 原始波形(24位) --")
        print(f"  样本数(降采样) : {len(points)}  时间跨度 {duration:.2f}s")
        print(f"  幅值范围       : {points.min():.0f} .. {points.max():.0f}")
        print(f"  峰值 RMS       : {np.sqrt(np.mean(points**2)):.1f}")
    else:
        print("警告: 未取到波形（可能采集时间过短或未收到帧）")
    print("=" * 60)


def _plot(sampler: _FeatureSampler, manager: EmgManager, save_path: Optional[str] = None):
    import matplotlib
    if save_path is None:
        matplotlib.use("TkAgg")  # 交互式弹窗
    else:
        matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    # 优先使用可用的中文字体，避免图内中文标签显示为方块
    for _name in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"):
        if _name in {f.name for f in fm.fontManager.ttflist}:
            matplotlib.rcParams["font.sans-serif"] = [_name]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    waveform, duration = manager.waveform_snapshot()
    waveforms = [np.asarray(w, dtype=np.float64) for w in waveform]

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    fig.suptitle("CH579 EMG — 板无关逻辑自测（真实 rehab_engine 流水线）")

    # 上：原始 24 位波形
    ax_w = axes[0]
    if waveforms and waveforms[0].size:
        x = np.linspace(-duration, 0.0, waveforms[0].size)
        ax_w.plot(x, waveforms[0], lw=0.6, color="#1f77b4")
        ax_w.set_ylabel("EMG1 raw (24-bit)")
        ax_w.set_title("原始波形 (recent 窗口，峰谷降采样)")
        ax_w.grid(True, alpha=0.3)
        ax_w.axhline(0, color="k", lw=0.5)
    else:
        ax_w.text(0.5, 0.5, "无波形", ha="center", va="center")

    # 下：RMS 特征趋势 + 状态
    ax_r = axes[1]
    if sampler.features:
        ts = [(f.host_ts_ns - sampler.features[0].host_ts_ns) / 1e9 for f in sampler.features]
        rms = [f.channels[0].rms if f.channels else 0.0 for f in sampler.features]
        states = [f.channels[0].state if f.channels else EmgMuscleState.REST
                  for f in sampler.features]
        ax_r.plot(ts, rms, lw=0.8, color="#d62728")
        ax_r.fill_between(ts, 0, rms, alpha=0.2, color="#d62728")
        ax_r.set_ylabel("RMS")
        ax_r.set_xlabel("时间 (s, 相对首帧)")
        ax_r.grid(True, alpha=0.3)
        # 用文字标注状态计数
        counts = {}
        for s in states:
            name = _state_name(s)
            counts[name] = counts.get(name, 0) + 1
        ax_r.set_title("特征趋势 (每个 25 样本块)  状态分布: " +
                       "  ".join(f"{k}={v}" for k, v in counts.items()))
    else:
        ax_r.text(0.5, 0.5, "无特征", ha="center", va="center")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        print(f"图已保存: {save_path}")
    else:
        plt.show()


def main() -> None:
    parser_ = argparse.ArgumentParser(description="板无关 EMG 波形自测")
    parser_.add_argument("--seconds", type=float, default=5.0, help="采集秒数")
    parser_.add_argument("--headless", action="store_true", help="不弹窗，仅打印统计")
    parser_.add_argument("--save", default=None, help="保存 PNG 路径")
    args = parser_.parse_args()

    sampler, manager = _run(args.seconds)
    _report(sampler, manager)

    if args.headless:
        return
    _plot(sampler, manager, save_path=args.save)


if __name__ == "__main__":
    main()
