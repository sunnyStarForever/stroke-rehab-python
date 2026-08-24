"""Pure-Python EMG acquisition primitives and manager.

This module is the Python counterpart of ``core/emg``.  Hardware transports
are kept behind a small callback API so the application layer owns lifecycle,
status and recording while an optional BLE library performs the I/O.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import re
import select
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .recorder import EmgRecorder


class EmgMuscleState(IntEnum):
    REST = 0
    SMOOTH_FLEX = 1
    TREMOR = 2
    FATIGUE = 3


@dataclass(frozen=True)
class EmgImuSample:
    """Optional raw six-axis sample carried by the CH579 BLE frame."""

    gyro: Tuple[int, int, int]
    accel: Tuple[int, int, int]
    trailer: bytes = b""


@dataclass(frozen=True)
class EmgRawSample:
    host_ts_ns: int
    packet_seq: int
    sample_index: int
    channels: Tuple[int, ...]
    imu: Optional[EmgImuSample] = None


@dataclass(frozen=True)
class EmgRawChunk:
    host_ts_ns: int
    seq: int
    sample_rate_hz: int
    channel_count: int
    interleaved_samples: Tuple[int, ...]

    @property
    def sample_count(self) -> int:
        if self.channel_count <= 0:
            return 0
        return len(self.interleaved_samples) // self.channel_count


@dataclass(frozen=True)
class EmgChannelFeature:
    channel: int
    rms: float = 0.0
    zcr: float = 0.0
    cv: float = 0.0
    fatigue_index: float = 0.0
    state: EmgMuscleState = EmgMuscleState.REST
    valid: bool = True
    envelope_mean: float = 0.0


@dataclass(frozen=True)
class EmgFeatureFrame:
    host_ts_ns: int
    seq: int
    sample_rate_hz: int
    channels: Tuple[EmgChannelFeature, ...]

    @property
    def valid(self) -> bool:
        return self.host_ts_ns > 0 and bool(self.channels)


@dataclass(frozen=True)
class EmgIntervalSummary:
    frame_count: int = 0
    channel_observations: int = 0
    active_ratio: float = 0.0
    fatigue_ratio: float = 0.0
    tremor_ratio: float = 0.0
    avg_rms: float = 0.0
    max_rms: float = 0.0
    avg_fatigue_index: float = 0.0
    dominant_state: EmgMuscleState = EmgMuscleState.REST


@dataclass(frozen=True)
class EmgBluetoothDevice:
    address: str
    name: str = ""
    rssi: int = 0
    connected: bool = False


@dataclass(frozen=True)
class EmgBluetoothScanResult:
    ok: bool
    message: str
    devices: Tuple[EmgBluetoothDevice, ...] = ()


class EmgFeatureProcessor:
    """Exact Python port of ``core/emg/EmgFeatureProcessor.cpp``."""

    @staticmethod
    def process(
        chunk: EmgRawChunk, active_threshold: float, noise_threshold: float
    ) -> EmgFeatureFrame:
        channels = max(0, min(2, int(chunk.channel_count)))
        samples = chunk.sample_count
        if (
            channels == 0
            or samples == 0
            or len(chunk.interleaved_samples) != channels * samples
        ):
            return EmgFeatureFrame(chunk.host_ts_ns, chunk.seq, chunk.sample_rate_hz, ())

        features = []
        for channel in range(channels):
            values = [
                int(chunk.interleaved_samples[index * channels + channel])
                for index in range(samples)
            ]
            total = float(sum(values))
            square_sum = float(sum(value * value for value in values))
            mean = total / samples
            mean_square = square_sum / samples
            variance = max(0.0, mean_square - mean * mean)
            rms = math.sqrt(mean_square)
            standard_deviation = math.sqrt(variance)
            mean_magnitude = abs(mean)
            cv = standard_deviation / mean_magnitude if mean_magnitude > 1.0e-12 else 0.0
            zero_crossings = sum(
                1
                for previous, value in zip(values, values[1:])
                if (previous < 0 <= value) or (previous >= 0 > value)
            )
            zcr = zero_crossings / (samples - 1) if samples > 1 else 0.0
            fatigue = min(1.0, max(0.0, cv / (1.0 + cv)))
            if rms < max(0.0, noise_threshold):
                state = EmgMuscleState.REST
            elif rms >= max(noise_threshold, active_threshold) and fatigue >= 0.5:
                state = EmgMuscleState.FATIGUE
            elif zcr >= 0.25:
                state = EmgMuscleState.TREMOR
            else:
                state = EmgMuscleState.SMOOTH_FLEX
            features.append(
                EmgChannelFeature(channel, rms, zcr, cv, fatigue, state)
            )
        return EmgFeatureFrame(
            chunk.host_ts_ns, chunk.seq, chunk.sample_rate_hz, tuple(features)
        )


class EmgFusionBuffer:
    """Thread-safe timestamp buffer matching the original EMG/vision fusion."""

    def __init__(self, keep_ns: int = 10_000_000_000) -> None:
        self.keep_ns = max(0, int(keep_ns))
        self._frames = deque()
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

    def push_feature(self, frame: EmgFeatureFrame) -> None:
        if not frame.valid:
            return
        with self._lock:
            self._frames.append(frame)
            newest = frame.host_ts_ns
            while (
                self._frames
                and self.keep_ns > 0
                and newest > self._frames[0].host_ts_ns
                and newest - self._frames[0].host_ts_ns > self.keep_ns
            ):
                self._frames.popleft()

    def latest(self) -> Optional[EmgFeatureFrame]:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def nearest(self, host_ts_ns: int, max_delta_ns: int) -> Optional[EmgFeatureFrame]:
        if max_delta_ns < 0:
            return None
        with self._lock:
            if not self._frames:
                return None
            best = min(self._frames, key=lambda frame: abs(frame.host_ts_ns - host_ts_ns))
            return best if abs(best.host_ts_ns - host_ts_ns) <= max_delta_ns else None

    def summary_for_interval(self, start_ns: int, end_ns: int) -> EmgIntervalSummary:
        with self._lock:
            frames = tuple(
                frame
                for frame in self._frames
                if frame.host_ts_ns >= start_ns
                and (end_ns <= 0 or frame.host_ts_ns <= end_ns)
            )
        channels = [channel for frame in frames for channel in frame.channels]
        if not channels:
            return EmgIntervalSummary(frame_count=len(frames))
        counts = [0, 0, 0, 0]
        for channel in channels:
            counts[int(channel.state)] += 1
        observations = len(channels)
        dominant = EmgMuscleState(max(range(4), key=lambda index: counts[index]))
        return EmgIntervalSummary(
            frame_count=len(frames),
            channel_observations=observations,
            active_ratio=sum(counts[1:]) / observations,
            fatigue_ratio=counts[3] / observations,
            tremor_ratio=counts[2] / observations,
            avg_rms=sum(channel.rms for channel in channels) / observations,
            max_rms=max(channel.rms for channel in channels),
            avg_fatigue_index=(
                sum(channel.fatigue_index for channel in channels) / observations
            ),
            dominant_state=dominant,
        )


class EmgBluetoothScanner:
    """Discover Bluetooth devices through Bleak without blocking an event loop."""

    def scan(self, seconds: int = 4) -> EmgBluetoothScanResult:
        timeout = float(max(1, min(int(seconds), 20)))
        result = []
        error = []

        def worker() -> None:
            try:
                result.append(asyncio.run(self._discover(timeout)))
            except Exception as exc:
                error.append(exc)

        thread = threading.Thread(target=worker, name="emg-ble-scan", daemon=True)
        thread.start()
        thread.join(timeout + 5.0)
        if thread.is_alive():
            return EmgBluetoothScanResult(False, "Bluetooth scan timed out")
        if error:
            return EmgBluetoothScanResult(False, str(error[0]))
        devices = tuple(result[0] if result else ())
        return EmgBluetoothScanResult(
            True, "scan finished" if devices else "no bluetooth devices found", devices
        )

    async def _discover(self, timeout: float) -> List[EmgBluetoothDevice]:
        try:
            from bleak import BleakScanner
        except ImportError as exc:
            raise RuntimeError("Bleak is not installed") from exc
        try:
            discovered = await BleakScanner.discover(timeout=timeout, return_adv=True)
        except TypeError:
            discovered = await BleakScanner.discover(timeout=timeout)
        devices = []
        values = discovered.values() if isinstance(discovered, dict) else discovered
        for item in values:
            device, advertisement = item if isinstance(item, tuple) else (item, None)
            rssi = int(getattr(advertisement, "rssi", getattr(device, "rssi", 0)) or 0)
            devices.append(
                EmgBluetoothDevice(
                    address=str(getattr(device, "address", "")),
                    name=str(getattr(device, "name", "") or ""),
                    rssi=rssi,
                )
            )
        devices.sort(
            key=lambda device: (-int(device.rssi), device.name.lower(), device.address.lower())
        )
        return devices


@dataclass(frozen=True)
class BleSequenceResult:
    accepted: bool = True
    dropped: int = 0
    duplicate: bool = False
    out_of_order: bool = False


@dataclass
class EmgRuntimeStatus:
    enabled: bool = False
    running: bool = False
    ble_connected: bool = False
    rpmsg_connected: bool = False
    recording: bool = False
    mode: str = "disabled"
    link_state: str = "disabled"
    capture_backend: str = "serial"
    device_profile: str = "esp32_emg"
    feature_backend: str = "disabled"
    message: str = "EMG disabled"
    raw_samples: int = 0
    raw_chunks: int = 0
    feature_frames: int = 0
    parse_errors: int = 0
    invalid_payloads: int = 0
    dropped_packets: int = 0
    duplicate_packets: int = 0
    out_of_order_packets: int = 0
    rpmsg_errors: int = 0
    invalid_feature_packets: int = 0
    ble_command_errors: int = 0
    ble_status_timeouts: int = 0
    estimated_sample_rate_hz: float = 0.0
    latest_feature: Optional[EmgFeatureFrame] = None
    configured_devices: int = 1
    connected_devices: int = 0
    device_labels: Tuple[str, ...] = ()
    device_connected: Tuple[bool, ...] = ()
    device_messages: Tuple[str, ...] = ()


class EmgBleNotifyParser:
    """Parse the ESP32 204-byte GATT Data TX payload.

    Layout is identical to ``EmgBleNotifyParser`` in the original C++ code:
    little-endian uint32 packet sequence followed by 25 samples x 2 int32
    channels.  Timestamps are reconstructed backwards from notification time.
    """

    PAYLOAD_BYTES = 204
    CHANNEL_COUNT = 2
    SAMPLES_PER_PACKET = 25
    _PACKET = struct.Struct("<I50i")

    def __init__(self) -> None:
        self._last_sequence: Optional[int] = None

    def parse(
        self, payload: bytes, arrival_ts_ns: int, sample_rate_hz: int
    ) -> Optional[Tuple[List[EmgRawSample], int]]:
        if len(payload) != self.PAYLOAD_BYTES or sample_rate_hz <= 0:
            return None
        unpacked = self._PACKET.unpack(payload)
        sequence = unpacked[0]
        values = unpacked[1:]
        interval_ns = 1_000_000_000 // sample_rate_hz
        history_ns = interval_ns * (self.SAMPLES_PER_PACKET - 1)
        first_ts_ns = max(0, arrival_ts_ns - history_ns)
        samples = [
            EmgRawSample(
                host_ts_ns=first_ts_ns + interval_ns * index,
                packet_seq=sequence,
                sample_index=index,
                channels=(values[index * 2], values[index * 2 + 1]),
            )
            for index in range(self.SAMPLES_PER_PACKET)
        ]
        return samples, sequence

    def observe_sequence(self, packet_seq: int) -> BleSequenceResult:
        packet_seq &= 0xFFFFFFFF
        if self._last_sequence is None:
            self._last_sequence = packet_seq
            return BleSequenceResult()
        forward = (packet_seq - self._last_sequence) & 0xFFFFFFFF
        if forward == 0:
            return BleSequenceResult(accepted=False, duplicate=True)
        if forward < 0x80000000:
            self._last_sequence = packet_seq
            return BleSequenceResult(dropped=forward - 1)
        return BleSequenceResult(accepted=False, out_of_order=True)

    def reset_sequence(self) -> None:
        self._last_sequence = None


class Ch579EmgImuNotifyParser:
    """Reassemble and parse the CH579 + ADS1292 + ICM20948 notify stream.

    The device example defines a 26-byte frame starting with ``AA AA``.  Six
    big-endian int16 IMU axes are followed by EMG1 and EMG2 as signed 24-bit
    big-endian values.  Only EMG1 is exposed to the rehabilitation EMG path.
    The final six bytes are preserved as an opaque trailer until the firmware
    protocol documents their meaning.
    """

    FRAME_HEADER = b"\xaa\xaa"
    FRAME_BYTES = 26

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._next_sequence = 0
        self._last_timestamp_ns: Optional[int] = None
        self.discarded_bytes = 0
        self.frames = 0

    @staticmethod
    def _signed_int24(value: bytes) -> int:
        return int.from_bytes(value, byteorder="big", signed=True)

    def reset(self) -> None:
        self._buffer.clear()
        self._next_sequence = 0
        self._last_timestamp_ns = None
        self.discarded_bytes = 0
        self.frames = 0

    def feed(
        self,
        payload: bytes,
        arrival_ts_ns: int,
        sample_rate_hz: int,
        include_imu: bool = False,
    ) -> List[EmgRawSample]:
        if not payload or arrival_ts_ns <= 0 or sample_rate_hz <= 0:
            return []
        self._buffer.extend(payload)
        parsed = []
        while len(self._buffer) >= len(self.FRAME_HEADER):
            start = self._buffer.find(self.FRAME_HEADER)
            if start < 0:
                # Keep a trailing 0xAA because it may be the first header byte
                # split across two BLE notifications.
                keep = 1 if self._buffer[-1:] == b"\xaa" else 0
                discarded = len(self._buffer) - keep
                self.discarded_bytes += discarded
                if keep:
                    self._buffer[:] = self._buffer[-1:]
                else:
                    self._buffer.clear()
                break
            if start:
                del self._buffer[:start]
                self.discarded_bytes += start
            if len(self._buffer) < self.FRAME_BYTES:
                break
            frame = bytes(self._buffer[:self.FRAME_BYTES])
            del self._buffer[:self.FRAME_BYTES]
            imu_values = struct.unpack(">6h", frame[2:14])
            emg1 = self._signed_int24(frame[14:17])
            imu = None
            if include_imu:
                imu = EmgImuSample(
                    gyro=tuple(imu_values[:3]),
                    accel=tuple(imu_values[3:]),
                    trailer=frame[20:26],
                )
            parsed.append(
                EmgRawSample(
                    host_ts_ns=arrival_ts_ns,
                    packet_seq=self._next_sequence,
                    sample_index=0,
                    channels=(emg1,),
                    imu=imu,
                )
            )
            self._next_sequence = (self._next_sequence + 1) & 0xFFFFFFFF
            self.frames += 1

        # A notification can contain several frames. Reconstruct their sample
        # times backwards from the common host arrival time, then enforce a
        # strictly increasing host timeline across notifications. The latter
        # matters when the estimated rate changes: a wider new interval can
        # otherwise move the first frame of a BLE burst behind the prior burst.
        if parsed:
            interval_ns = 1_000_000_000 // sample_rate_hz
            first_ts_ns = max(0, arrival_ts_ns - interval_ns * (len(parsed) - 1))
            previous_ts_ns = self._last_timestamp_ns
            timestamped = []
            for index, sample in enumerate(parsed):
                timestamp_ns = first_ts_ns + index * interval_ns
                if previous_ts_ns is not None:
                    timestamp_ns = max(timestamp_ns, previous_ts_ns + 1)
                timestamped.append(replace(sample, host_ts_ns=timestamp_ns))
                previous_ts_ns = timestamp_ns
            parsed = timestamped
            self._last_timestamp_ns = previous_ts_ns
        return parsed


class EmgSignalFilter:
    """Stateful high-pass plus mains-notch filter for one EMG channel.

    The filter runs on Linux before 24-bit samples are shifted into RPMsg's
    signed 16-bit payload. It deliberately has no adaptive gain so RMS values
    remain comparable across time and sessions.
    """

    def __init__(
        self,
        highpass_hz: float = 10.0,
        notch_hz: float = 50.0,
        notch_q: float = 30.0,
    ) -> None:
        self.highpass_hz = max(0.0, float(highpass_hz))
        self.notch_hz = max(0.0, float(notch_hz))
        self.notch_q = max(0.1, float(notch_q))
        self.reset()

    def reset(self) -> None:
        self._sample_rate_hz = 0.0
        self._hp_alpha = 0.0
        self._previous_x: Optional[float] = None
        self._previous_hp = 0.0
        self._notch_enabled = False
        self._b0 = self._b1 = self._b2 = 0.0
        self._a1 = self._a2 = 0.0
        self._z1 = self._z2 = 0.0

    def process(self, value: int, sample_rate_hz: float) -> float:
        rate = max(1.0, float(sample_rate_hz))
        if (
            self._sample_rate_hz <= 0.0
            or abs(rate - self._sample_rate_hz) / self._sample_rate_hz >= 0.25
        ):
            self._configure(rate)

        current = float(value)
        if self._previous_x is None:
            # Initialise from the electrode baseline instead of emitting a
            # full-scale startup impulse.
            self._previous_x = current
            highpassed = 0.0
        elif self._hp_alpha > 0.0:
            highpassed = self._hp_alpha * (
                self._previous_hp + current - self._previous_x
            )
            self._previous_x = current
            self._previous_hp = highpassed
        else:
            self._previous_x = current
            highpassed = current

        if not self._notch_enabled:
            return highpassed
        filtered = self._b0 * highpassed + self._z1
        self._z1 = self._b1 * highpassed - self._a1 * filtered + self._z2
        self._z2 = self._b2 * highpassed - self._a2 * filtered
        return filtered

    def _configure(self, sample_rate_hz: float) -> None:
        self._sample_rate_hz = sample_rate_hz
        cutoff = min(self.highpass_hz, sample_rate_hz * 0.45)
        if cutoff > 0.0:
            rc = 1.0 / (2.0 * math.pi * cutoff)
            dt = 1.0 / sample_rate_hz
            self._hp_alpha = rc / (rc + dt)
        else:
            self._hp_alpha = 0.0

        self._notch_enabled = 0.0 < self.notch_hz < sample_rate_hz * 0.45
        if self._notch_enabled:
            omega = 2.0 * math.pi * self.notch_hz / sample_rate_hz
            alpha = math.sin(omega) / (2.0 * self.notch_q)
            a0 = 1.0 + alpha
            cosine = math.cos(omega)
            self._b0 = 1.0 / a0
            self._b1 = -2.0 * cosine / a0
            self._b2 = 1.0 / a0
            self._a1 = -2.0 * cosine / a0
            self._a2 = (1.0 - alpha) / a0
        self._z1 = self._z2 = 0.0


@dataclass(frozen=True)
class EmgRpmsgError:
    seq: int
    host_ts_ns: int
    error_code: int
    detail: int
    message: str


class EmgRpmsgProtocol:
    """Codec for the packed v1 structures in CPU1 ``emg_protocol.h``."""

    MAGIC = 0x31474D45
    VERSION = 1
    MAX_PACKET_BYTES = 256
    MAX_CHANNELS = 4
    RAW_SCALAR_CAPACITY = 64
    MAX_RAW_SAMPLES = RAW_SCALAR_CAPACITY
    CONFIG_ACK_FLAGS = 0x43464731  # "CFG1"
    HEADER = struct.Struct("<IHHHHIQIHH")
    CONFIG = struct.Struct("<ffHHI")
    RAW_PREFIX = struct.Struct("<HH")
    RAW_SAMPLES = struct.Struct("<64h")
    FEATURE_PREFIX = struct.Struct("<HH")
    CHANNEL_FEATURE = struct.Struct("<fffHBBf")
    HEARTBEAT = struct.Struct("<II")
    ERROR = struct.Struct("<HH48s")
    RAW_CHUNK = 1
    FEATURE = 2
    CONFIG_MESSAGE = 3
    HEARTBEAT_MESSAGE = 4
    ERROR_MESSAGE = 5

    @classmethod
    def _header(
        cls,
        message_type: int,
        seq: int = 0,
        host_ts_ns: int = 0,
        sample_rate_hz: int = 1000,
        channel_count: int = 2,
        total_size: int = 0,
    ) -> bytes:
        return cls.HEADER.pack(
            cls.MAGIC,
            cls.VERSION,
            cls.HEADER.size,
            message_type,
            total_size,
            seq & 0xFFFFFFFF,
            host_ts_ns,
            max(1, min(0xFFFFFFFF, int(sample_rate_hz))),
            channel_count,
            0,
        )

    @classmethod
    def pack_config(cls, config: Any) -> bytes:
        channel_count = max(1, min(cls.MAX_CHANNELS, int(getattr(config, "channel_count", 2))))
        raw_samples = max(
            1,
            min(cls.RAW_SCALAR_CAPACITY // channel_count,
                int(getattr(config, "raw_chunk_samples", 25))),
        )
        payload = cls.CONFIG.pack(
            float(getattr(config, "active_threshold", 800.0)),
            float(getattr(config, "noise_threshold", 15.0)),
            max(1, min(0xFFFF, int(getattr(config, "window_size", 1000)))),
            raw_samples,
            0,
        )
        total_size = cls.HEADER.size + len(payload)
        return cls._header(
            cls.CONFIG_MESSAGE,
            total_size=total_size,
            sample_rate_hz=int(getattr(config, "sample_rate_hz", 1000)),
            channel_count=channel_count,
        ) + payload

    @classmethod
    def pack_raw_chunk(cls, chunk: EmgRawChunk) -> Optional[bytes]:
        count = chunk.sample_count
        expected = chunk.channel_count * count
        if (
            chunk.host_ts_ns <= 0
            or chunk.channel_count <= 0
            or chunk.channel_count > cls.MAX_CHANNELS
            or count <= 0
            or count * chunk.channel_count > cls.RAW_SCALAR_CAPACITY
            or len(chunk.interleaved_samples) != expected
        ):
            return None
        saturated = [max(-32768, min(32767, int(value)))
                     for value in chunk.interleaved_samples]
        padded = saturated + [0] * (cls.RAW_SCALAR_CAPACITY - expected)
        payload = (cls.RAW_PREFIX.pack(count, expected)
                   + cls.RAW_SAMPLES.pack(*padded))
        total_size = cls.HEADER.size + len(payload)
        return cls._header(
            cls.RAW_CHUNK,
            seq=chunk.seq,
            host_ts_ns=chunk.host_ts_ns,
            sample_rate_hz=chunk.sample_rate_hz,
            channel_count=chunk.channel_count,
            total_size=total_size,
        ) + payload

    @classmethod
    def unpack_header(cls, packet: bytes):
        if len(packet) < cls.HEADER.size:
            return None
        header = cls.HEADER.unpack_from(packet)
        magic, version, header_size, _kind, total_size = header[:5]
        if (magic != cls.MAGIC or version != cls.VERSION
                or header_size != cls.HEADER.size
                or total_size != len(packet)
                or total_size > cls.MAX_PACKET_BYTES):
            return None
        return header

    @classmethod
    def parse_feature(cls, packet: bytes) -> Optional[EmgFeatureFrame]:
        header = cls.unpack_header(packet)
        expected_size = (cls.HEADER.size + cls.FEATURE_PREFIX.size
                         + cls.MAX_CHANNELS * cls.CHANNEL_FEATURE.size)
        if header is None or len(packet) != expected_size:
            return None
        (_, _, _, message_type, _, seq, host_ts_ns, sample_rate_hz,
         channel_count, _reserved) = header
        window_size, feature_count = cls.FEATURE_PREFIX.unpack_from(
            packet, cls.HEADER.size)
        if (
            message_type != cls.FEATURE
            or not 1 <= channel_count <= cls.MAX_CHANNELS
            or feature_count != channel_count
            or window_size <= 0
        ):
            return None
        channels = []
        base = cls.HEADER.size + cls.FEATURE_PREFIX.size
        for index in range(feature_count):
            offset = base + index * cls.CHANNEL_FEATURE.size
            rms, cv, fatigue, zcr, state_value, valid, envelope = (
                cls.CHANNEL_FEATURE.unpack_from(packet, offset))
            if (
                not all(math.isfinite(value) for value in (rms, cv, fatigue, envelope))
                or state_value > int(EmgMuscleState.FATIGUE)
            ):
                return None
            if valid:
                channels.append(
                    EmgChannelFeature(
                        channel=index,
                        rms=rms,
                        zcr=float(zcr),
                        cv=cv,
                        fatigue_index=fatigue,
                        state=EmgMuscleState(state_value),
                        valid=True,
                        envelope_mean=envelope,
                    )
                )
        frame = EmgFeatureFrame(host_ts_ns, seq, sample_rate_hz, tuple(channels))
        return frame if frame.valid else None

    @classmethod
    def parse_heartbeat(cls, packet: bytes) -> Optional[int]:
        header = cls.unpack_header(packet)
        if (header is None or header[3] != cls.HEARTBEAT_MESSAGE
                or len(packet) != cls.HEADER.size + cls.HEARTBEAT.size):
            return None
        _uptime_ms, flags = cls.HEARTBEAT.unpack_from(packet, cls.HEADER.size)
        return flags

    @classmethod
    def parse_error(cls, packet: bytes) -> Optional[EmgRpmsgError]:
        header = cls.unpack_header(packet)
        if (header is None or header[3] != cls.ERROR_MESSAGE
                or len(packet) != cls.HEADER.size + cls.ERROR.size):
            return None
        error_code, detail, message = cls.ERROR.unpack_from(packet, cls.HEADER.size)
        return EmgRpmsgError(
            seq=header[5], host_ts_ns=header[6], error_code=error_code,
            detail=detail,
            message=message.split(b"\0", 1)[0].decode("utf-8", "replace"),
        )


class EmgRpmsgClient:
    """Linux rpmsg-char client owned by the Python application layer."""

    # _IOW(0xb5, 0x1, struct rpmsg_endpoint_info[40]) on Linux.
    RPMSG_CREATE_EPT_IOCTL = 0x4028B501
    # _IO(0xb5, 0x2), issued on the endpoint character device.
    RPMSG_DESTROY_EPT_IOCTL = 0xB502
    RPMSG_ADDR_ANY = 0xFFFFFFFF

    def __init__(self, config: Any) -> None:
        self._config = config
        self._ctrl_fd = -1
        self._data_fd = -1
        self._connected = threading.Event()
        self._config_done = threading.Event()
        self._endpoint_open = False
        self._last_protocol_error: Optional[EmgRpmsgError] = None
        self._reader_running = threading.Event()
        self._reader: Optional[threading.Thread] = None
        self._io_lock = threading.Lock()
        self._feature_callback: Optional[Callable[[EmgFeatureFrame], None]] = None
        self._status_callback: Optional[Callable[[str], None]] = None
        self.invalid_feature_packets = 0
        self.protocol_errors = 0

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set()

    def set_on_feature(self, callback) -> None:
        self._feature_callback = callback

    def set_on_status(self, callback) -> None:
        self._status_callback = callback

    def connect(self) -> bool:
        if self.is_connected:
            return True
        if not bool(getattr(self._config, "rpmsg_enabled", True)):
            self._emit("EMG RPMsg disabled by config")
            return False
        if os.name != "posix":
            self._emit("EMG RPMsg is only available on Linux")
            return False
        ctrl_path = str(getattr(self._config, "rpmsg_ctrl_device", "/dev/rpmsg_ctrl0"))
        data_path = str(getattr(self._config, "rpmsg_data_device", "/dev/rpmsg0"))
        endpoint = str(getattr(self._config, "rpmsg_endpoint_name", "emg_rpmsg"))
        if not os.path.exists(ctrl_path):
            self._emit("RPMsg device not found; start remoteproc0 and load rpmsg_char")
            return False
        try:
            import fcntl

            self._ctrl_fd = os.open(ctrl_path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
            name = endpoint.encode("ascii", "strict")[:31].ljust(32, b"\x00")
            endpoint_info = struct.pack("<32sII", name, self.RPMSG_ADDR_ANY, 0)
            fcntl.ioctl(self._ctrl_fd, self.RPMSG_CREATE_EPT_IOCTL, endpoint_info)

            # /dev/rpmsg0 由内核动态创建，udev 设置用户组和权限需要一点时间。
            deadline = time.monotonic() + 2.0
            last_error: Optional[OSError] = None

            while time.monotonic() < deadline:
                try:
                    self._data_fd = os.open(
                        data_path,
                        os.O_RDWR | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0),
                    )
                    last_error = None
                    break
                except (FileNotFoundError, PermissionError) as exc:
                    last_error = exc
                    time.sleep(0.02)

            if self._data_fd < 0:
                if last_error is not None:
                    raise last_error
                raise FileNotFoundError(f"RPMsg data device did not appear: {data_path}")
        except (OSError, ValueError, UnicodeError) as exc:
            self._emit(f"EMG RPMsg connect failed: {exc}")
            self.close()
            return False
        self.invalid_feature_packets = 0
        self.protocol_errors = 0
        self._last_protocol_error = None
        self._config_done.clear()
        self._endpoint_open = True
        self._reader_running.set()
        self._reader = threading.Thread(target=self._read_loop, name="emg-rpmsg", daemon=True)
        self._reader.start()
        self._emit(f"EMG RPMsg endpoint opened endpoint={endpoint}; waiting for CPU1 CONFIG ACK")
        if not self.send_config():
            self.close()
            return False
        timeout_ms = max(
            1, int(getattr(self._config, "rpmsg_config_timeout_ms", 1500)))
        if not self._config_done.wait(timeout_ms / 1000.0):
            self._emit("EMG RPMsg CONFIG ACK timeout")
            self.close()
            return False
        if self._last_protocol_error is not None:
            error = self._last_protocol_error
            self._emit(
                f"EMG CPU1 rejected CONFIG: code={error.error_code} "
                f"detail={error.detail} message={error.message}")
            self.close()
            return False
        if not self._connected.is_set():
            self._emit("EMG RPMsg CONFIG was not accepted")
            self.close()
            return False
        self._emit(f"EMG RPMsg ready endpoint={endpoint}")
        return True

    def close(self) -> None:
        self._reader_running.clear()
        self._config_done.set()
        if self._reader and self._reader is not threading.current_thread():
            self._reader.join(timeout=1.0)
        self._reader = None
        with self._io_lock:
            if self._data_fd >= 0 and os.name == "posix":
                try:
                    import fcntl

                    fcntl.ioctl(self._data_fd, self.RPMSG_DESTROY_EPT_IOCTL)
                except (ImportError, OSError):
                    # Closing the descriptors is still required when the
                    # endpoint has already disappeared with remoteproc.
                    pass
            for name in ("_data_fd", "_ctrl_fd"):
                descriptor = getattr(self, name)
                if descriptor >= 0:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass
                    setattr(self, name, -1)
        self._endpoint_open = False
        if self._connected.is_set():
            self._connected.clear()
            self._emit("EMG RPMsg disconnected")

    def send_config(self) -> bool:
        return self._write_packet(
            EmgRpmsgProtocol.pack_config(self._config), allow_unready=True)

    def send_raw_chunk(self, chunk: EmgRawChunk) -> bool:
        packet = EmgRpmsgProtocol.pack_raw_chunk(chunk)
        if packet is None:
            self._emit("EMG RPMsg raw chunk rejected by protocol bounds")
            return False
        return self._write_packet(packet)

    def _write_packet(self, packet: bytes, allow_unready: bool = False) -> bool:
        if ((not self.is_connected and not (allow_unready and self._endpoint_open))
                or not packet or len(packet) > 256):
            return False
        with self._io_lock:
            if self._data_fd < 0:
                return False
            offset = 0
            try:
                while offset < len(packet):
                    written = os.write(self._data_fd, packet[offset:])
                    if written <= 0:
                        raise OSError("zero-byte RPMsg write")
                    offset += written
                return True
            except OSError as exc:
                self._connected.clear()
                self._emit(f"EMG RPMsg write failed: {exc}")
                return False

    def _read_loop(self) -> None:
        poller = select.poll()
        poller.register(self._data_fd, select.POLLIN)
        timeout = max(1, int(getattr(self._config, "rpmsg_poll_timeout_ms", 5)))
        while self._reader_running.is_set():
            try:
                ready = poller.poll(timeout)
                if not ready:
                    continue
                packet = os.read(self._data_fd, EmgRpmsgProtocol.MAX_PACKET_BYTES)
            except BlockingIOError:
                continue
            except OSError as exc:
                self._emit(f"EMG RPMsg read/poll failed: {exc}")
                break
            error = EmgRpmsgProtocol.parse_error(packet)
            if error is not None:
                self.protocol_errors += 1
                self._last_protocol_error = error
                self._emit(
                    f"EMG CPU1 error code={error.error_code} detail={error.detail} "
                    f"message={error.message}")
                self._config_done.set()
                continue
            flags = EmgRpmsgProtocol.parse_heartbeat(packet)
            if flags is not None:
                if flags & EmgRpmsgProtocol.CONFIG_ACK_FLAGS:
                    self._connected.set()
                    self._config_done.set()
                    self._emit("EMG RPMsg CONFIG ACK received")
                continue
            frame = EmgRpmsgProtocol.parse_feature(packet)
            if frame is None:
                self.invalid_feature_packets += 1
                self._emit("EMG RPMsg rejected invalid v1 packet")
            elif self._feature_callback:
                self._feature_callback(frame)
        self._connected.clear()

    def _emit(self, message: str) -> None:
        if self._status_callback:
            self._status_callback(message)


class BleGattCapture:
    """Optional Bleak-based implementation of the firmware GATT handshake."""

    def __init__(self, config: Any, scanner_cls=None, client_cls=None,
                 clock_ns=time.monotonic_ns) -> None:
        self._config = config
        self._scanner_cls = scanner_cls
        self._client_cls = client_cls
        self._clock_ns = clock_ns
        self._parser = EmgBleNotifyParser()
        self._ch579_parser = Ch579EmgImuNotifyParser()
        self._sample_callback: Optional[Callable[[EmgRawSample], None]] = None
        self._status_callback: Optional[Callable[[str], None]] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_async: Optional[asyncio.Event] = None
        self._running = threading.Event()
        self._connected = threading.Event()
        self._streaming = threading.Event()
        self._startup_done = threading.Event()
        self._startup_ok = False
        self._lock = threading.Lock()
        self.invalid_payloads = 0
        self.dropped_packets = 0
        self.duplicate_packets = 0
        self.out_of_order_packets = 0
        self.command_errors = 0
        self.status_timeouts = 0
        # 实际采样率估算：按 1 秒滑窗统计解码样本数，BLE 突发到达不影响慢时钟。
        self._window_samples = 0
        self._window_start_ns = 0
        self.estimated_sample_rate_hz = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set()

    def start(self, on_sample, on_status=None) -> bool:
        if self._running.is_set():
            return self._streaming.is_set()
        self._sample_callback = on_sample
        self._status_callback = on_status
        if self._scanner_cls is None or self._client_cls is None:
            try:
                from bleak import BleakClient, BleakScanner
            except ImportError:
                self._emit("EMG BLE backend unavailable: install bleak")
                return False
            self._scanner_cls = BleakScanner
            self._client_cls = BleakClient
        required = (
            ("ch579_control_char_uuid", "ch579_data_char_uuid")
            if self._profile() == "ch579_ads1292"
            else ("ble_command_rx_uuid", "ble_status_tx_uuid", "ble_notify_char_uuid")
        )
        if any(not str(getattr(self._config, name, "")).strip() for name in required):
            self._emit(f"EMG BLE {self._profile()} configuration is missing required UUIDs")
            return False
        self._parser.reset_sequence()
        self._ch579_parser.reset()
        self._reset_diagnostics()
        self._startup_done.clear()
        self._startup_ok = False
        self._running.set()
        self._thread = threading.Thread(
            target=self._thread_main, name="emg-ble-gatt", daemon=True
        )
        self._thread.start()
        timeout_seconds = self._startup_timeout_seconds()
        if not self._startup_done.wait(timeout_seconds):
            self.status_timeouts += 1
            self._emit(f"EMG BLE startup timeout after {timeout_seconds:.1f}s")
            self.stop()
            return False
        if not self._startup_ok:
            self.stop()
            return False
        return True

    def stop(self) -> None:
        self._running.clear()
        loop, stop_event = self._loop, self._stop_async
        if loop is not None and stop_event is not None and loop.is_running():
            loop.call_soon_threadsafe(stop_event.set)
        if self._thread and self._thread is not threading.current_thread():
            startup_timeout = self._startup_timeout_seconds()
            self._thread.join(timeout=max(self._command_timeout_seconds(), startup_timeout) + 2.0)
        self._thread = None
        self._connected.clear()
        self._streaming.clear()

    def _thread_main(self) -> None:
        try:
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(
                    0, {int(getattr(self._config, "worker_cpu", 0))}
                )
            asyncio.run(self._run())
        except Exception as exc:
            self.command_errors += 1
            self._emit(f"EMG BLE failed: {exc}")
        finally:
            self._startup_done.set()
            self._running.clear()
            self._connected.clear()
            self._streaming.clear()
            self._loop = None
            self._stop_async = None

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_async = asyncio.Event()
        target = await self._resolve_target()
        if target is None:
            self._emit("EMG BLE device not found")
            return

        async with self._client_cls(target) as client:
            self._connected.set()
            if self._profile() == "ch579_ads1292":
                settle_seconds = max(
                    0.0,
                    min(
                        5.0,
                        int(getattr(self._config, "ble_gatt_settle_ms", 1000))
                        / 1000.0,
                    ),
                )
                if settle_seconds:
                    self._emit(
                        f"EMG BLE CH579 connected; waiting {settle_seconds:.1f}s "
                        "for GATT to settle"
                    )
                    await asyncio.sleep(settle_seconds)
                await self._run_ch579(client)
            else:
                await self._run_esp32(client)

    async def _run_esp32(self, client) -> None:
        """Run the original ESP32 command/status/data GATT contract."""

        start_ack = asyncio.Event()
        stop_ack = asyncio.Event()

        def on_status(_sender, payload: bytearray) -> None:
            response = bytes(payload).rstrip(b"\x00\r\n").decode("ascii", "replace")
            if response == "EMG_START_OK":
                self._streaming.set()
                start_ack.set()
                self._emit("EMG BLE streaming started: EMG_START_OK")
            elif response == "EMG_STOP_OK":
                stop_ack.set()
            elif response == "UNKNOWN_COMMAND":
                self.command_errors += 1
                self._emit("EMG BLE device rejected command: UNKNOWN_COMMAND")
            elif response:
                self._emit(f"EMG BLE status: {response}")

        def on_data(_sender, payload: bytearray) -> None:
            if not self._streaming.is_set():
                return
            parsed = self._parser.parse(
                bytes(payload), time.monotonic_ns(), self._sample_rate_hz()
            )
            if parsed is None:
                self.invalid_payloads += 1
                return
            samples, packet_seq = parsed
            sequence = self._parser.observe_sequence(packet_seq)
            self.dropped_packets += sequence.dropped
            self.duplicate_packets += int(sequence.duplicate)
            self.out_of_order_packets += int(sequence.out_of_order)
            if sequence.accepted and self._sample_callback:
                for sample in samples:
                    self._sample_callback(sample)
            if sequence.accepted:
                self._count_samples(len(samples))

        status_uuid = str(self._config.ble_status_tx_uuid)
        data_uuid = str(self._config.ble_notify_char_uuid)
        command_uuid = str(self._config.ble_command_rx_uuid)
        await client.start_notify(status_uuid, on_status)
        await client.start_notify(data_uuid, on_data)
        try:
            await client.write_gatt_char(command_uuid, b"START_EMG", response=True)
            self._emit("EMG BLE START_EMG sent; waiting for EMG_START_OK")
            try:
                await asyncio.wait_for(start_ack.wait(), self._command_timeout_seconds())
            except asyncio.TimeoutError:
                self.status_timeouts += 1
                self._emit("EMG BLE timeout waiting for EMG_START_OK")
                return
            self._startup_ok = True
            self._startup_done.set()
            await self._stop_async.wait()
            self._streaming.clear()
            try:
                await client.write_gatt_char(command_uuid, b"STOP_EMG", response=True)
                self._emit("EMG BLE STOP_EMG sent; waiting for EMG_STOP_OK")
                await asyncio.wait_for(stop_ack.wait(), self._command_timeout_seconds())
                self._emit("EMG BLE stopped: EMG_STOP_OK")
            except asyncio.TimeoutError:
                self.status_timeouts += 1
                self._emit("EMG BLE stopped without EMG_STOP_OK")
            except Exception as exc:
                self.command_errors += 1
                self._emit(f"EMG BLE STOP_EMG failed: {exc}")
        finally:
            await client.stop_notify(data_uuid)
            await client.stop_notify(status_uuid)

    async def _run_ch579(self, client) -> None:
        """Run the CH579 FFE1 control + FFE4 streaming contract."""
        data_uuid = str(self._config.ch579_data_char_uuid)
        control_uuid = str(self._config.ch579_control_char_uuid)
        first_data = asyncio.Event()

        def on_data(_sender, payload: bytearray) -> None:
            if not self._streaming.is_set():
                return
            discarded_before = self._ch579_parser.discarded_bytes
            samples = self._ch579_parser.feed(
                bytes(payload),
                time.monotonic_ns(),
                self._sample_rate_hz(),
                include_imu=bool(getattr(self._config, "ble_imu_enabled", False)),
            )
            if self._ch579_parser.discarded_bytes > discarded_before:
                self.invalid_payloads += 1
            self._count_samples(len(samples))
            if self._sample_callback:
                for sample in samples:
                    self._sample_callback(sample)
            if samples:
                first_data.set()

        await client.start_notify(data_uuid, on_data)
        try:
            # This firmware has no independent status characteristic or ACK.
            # A successful GATT write is therefore the start confirmation.
            self._streaming.set()
            try:
                await client.write_gatt_char(control_uuid, b"1", response=True)
            except Exception:
                self._streaming.clear()
                raise
            try:
                first_data_timeout = max(
                    0.1,
                    int(getattr(self._config, "ble_first_data_timeout_ms", 3000))
                    / 1000.0,
                )
                await asyncio.wait_for(first_data.wait(), first_data_timeout)
            except asyncio.TimeoutError:
                self.status_timeouts += 1
                self._streaming.clear()
                self._emit(
                    "EMG BLE CH579 connected but no valid data frame was received"
                )
                try:
                    await client.write_gatt_char(control_uuid, b"2", response=True)
                except Exception:
                    pass
                return
            self._startup_ok = True
            self._startup_done.set()
            self._emit("EMG BLE CH579 streaming started (command 1)")
            await self._stop_async.wait()
            self._streaming.clear()
            await client.write_gatt_char(control_uuid, b"2", response=True)
            self._emit("EMG BLE CH579 stopped (command 2)")
        finally:
            await client.stop_notify(data_uuid)

    async def _resolve_target(self):
        address = str(getattr(self._config, "ble_address", "")).strip()
        if address:
            # Passing a raw MAC to BleakClient only works reliably when BlueZ
            # still has that device cached.  Resolve it through an active scan
            # on every startup, as the vendor example does, so a board reboot
            # or cache eviction does not turn a valid saved selection into
            # BleakDeviceNotFoundError.
            timeout = float(
                max(
                    1,
                    min(
                        20,
                        int(getattr(self._config, "ble_target_scan_seconds", 8)),
                    ),
                )
            )
            self._emit(f"EMG BLE scanning for selected device {address}")
            finder = getattr(self._scanner_cls, "find_device_by_address", None)
            if callable(finder):
                target = await finder(address, timeout=timeout)
                if target is not None:
                    self._emit(f"EMG BLE selected device found: {address}")
                    return target
            else:
                discovered = await self._scanner_cls.discover(timeout=timeout)
                values = (
                    discovered.values()
                    if isinstance(discovered, dict)
                    else discovered
                )
                for item in values:
                    device = item[0] if isinstance(item, tuple) else item
                    if str(getattr(device, "address", "")).strip().upper() == address.upper():
                        self._emit(f"EMG BLE selected device found: {address}")
                        return device
            self._emit(
                f"EMG BLE selected device {address} was not advertising during "
                f"the {timeout:.0f}s scan"
            )
            return None
        prefix_field = (
            "ch579_ble_name_prefix"
            if self._profile() == "ch579_ads1292"
            else "ble_name_prefix"
        )
        prefix = str(getattr(self._config, prefix_field, "")).strip()
        if not prefix:
            self._emit(
                "EMG BLE device is not selected; scan and select the CH579 device in settings"
            )
            return None
        devices = await self._scanner_cls.discover(timeout=4.0)
        for device in devices:
            if str(getattr(device, "name", "") or "").startswith(prefix):
                return device
        return None

    def _profile(self) -> str:
        value = str(getattr(self._config, "ble_device_profile", "esp32_emg")).strip().lower()
        aliases = {
            "esp32": "esp32_emg",
            "legacy": "esp32_emg",
            "ch579": "ch579_ads1292",
            "ch579_emg": "ch579_ads1292",
        }
        return aliases.get(value, value or "esp32_emg")

    def _sample_rate_hz(self) -> int:
        # 优先使用实际估算采样率；尚未估算出（前 1 秒窗口内）时才退回配置默认值。
        if self.estimated_sample_rate_hz > 0.0:
            return max(1, int(round(self.estimated_sample_rate_hz)))
        return max(1, int(getattr(self._config, "sample_rate_hz", 1000)))

    def _count_samples(self, decoded: int) -> None:
        """按 1 秒滑窗统计解码样本数，估算实际采样率。

        BLE 通知按整包到达（ESP32 每包 25 样本、CH579 每包数个 26 字节帧），
        但统计的是解码后的样本数而非到达包数，因此突发到达不会虚高采样率。
        """
        if decoded <= 0:
            return
        now = self._clock_ns()
        if self._window_samples == 0:
            self._window_start_ns = now
        self._window_samples += decoded
        elapsed = now - self._window_start_ns
        if elapsed >= 1_000_000_000:
            self.estimated_sample_rate_hz = (
                self._window_samples * 1e9 / elapsed
            )
            self._window_samples = 0

    def _command_timeout_seconds(self) -> float:
        timeout_ms = max(1000, int(getattr(self._config, "ble_command_timeout_ms", 5000)))
        return timeout_ms / 1000.0

    def _startup_timeout_seconds(self) -> float:
        configured = max(
            2.0,
            int(getattr(self._config, "ble_startup_timeout_ms", 15000)) / 1000.0,
        )
        if self._profile() != "ch579_ads1292":
            return configured
        # Worst-case startup includes target discovery, GATT settling and the
        # wait for the first complete 26-byte frame.  Old user configs commonly
        # contain a 15 s timeout, which is shorter than that full sequence.
        required = (
            max(1, min(20, int(getattr(self._config, "ble_target_scan_seconds", 8))))
            + max(0, min(5000, int(getattr(self._config, "ble_gatt_settle_ms", 1000))))
            / 1000.0
            + max(100, int(getattr(self._config, "ble_first_data_timeout_ms", 3000)))
            / 1000.0
            + 5.0
        )
        return max(configured, required)

    def _emit(self, message: str) -> None:
        callback = self._status_callback
        if callback:
            callback(message)

    def _reset_diagnostics(self) -> None:
        self.invalid_payloads = 0
        self.dropped_packets = 0
        self.duplicate_packets = 0
        self.out_of_order_packets = 0
        self.command_errors = 0
        self.status_timeouts = 0
        self._window_samples = 0
        self._window_start_ns = 0
        self.estimated_sample_rate_hz = 0.0


class SerialEmgCapture:
    """Text-protocol serial/rfcomm capture matching EmgBleSerialCapture.cpp."""

    def __init__(self, config: Any, serial_factory=None, clock_ns=time.monotonic_ns) -> None:
        self._config = config
        self._serial_factory = serial_factory
        self._clock_ns = clock_ns
        self._serial = None
        self._sample_callback: Optional[Callable[[EmgRawSample], None]] = None
        self._status_callback: Optional[Callable[[str], None]] = None
        self._running = threading.Event()
        self._connected = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.parse_errors = 0
        self.estimated_sample_rate_hz = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set()

    @staticmethod
    def parse_text_line(
        line: str,
        expected_channels: int,
        host_ts_ns: Optional[int] = None,
    ) -> Optional[EmgRawSample]:
        clean = line.strip()
        if not clean.startswith("EMG,"):
            return None
        parts = [part.strip() for part in clean.split(",")]
        channel_count = max(1, int(expected_channels))
        if len(parts) < 2 + channel_count:
            return None
        try:
            sequence = int(parts[1], 10)
            if sequence < 0 or sequence > 0xFFFFFFFF:
                return None
            channels = []
            for index in range(channel_count):
                value = int(parts[2 + index], 10)
                channels.append(max(-(2**31), min(2**31 - 1, value)))
        except ValueError:
            return None
        return EmgRawSample(
            host_ts_ns if host_ts_ns is not None else time.monotonic_ns(),
            sequence,
            0,
            tuple(channels),
        )

    def start(self, on_sample, on_status=None) -> bool:
        if self._running.is_set():
            return True
        self._sample_callback = on_sample
        self._status_callback = on_status
        factory = self._serial_factory
        if factory is None:
            try:
                import serial
            except ImportError:
                self._emit("EMG serial backend unavailable: install pyserial")
                return False
            factory = serial.Serial
        device = str(getattr(self._config, "serial_device", "/dev/rfcomm0"))
        baud = int(getattr(self._config, "serial_baud_rate", 115200))
        try:
            self._serial = factory(port=device, baudrate=baud, timeout=0.1)
        except Exception as exc:
            self._emit(f"EMG serial open failed: {device} ({exc})")
            return False
        self.parse_errors = 0
        self.estimated_sample_rate_hz = 0.0
        self._running.set()
        self._connected.set()
        self._thread = threading.Thread(target=self._read_loop, name="emg-serial", daemon=True)
        self._thread.start()
        self._emit(f"EMG serial connected: {device}")
        return True

    def stop(self) -> None:
        self._running.clear()
        serial_port = self._serial
        if serial_port is not None:
            try:
                serial_port.cancel_read()
            except (AttributeError, OSError):
                pass
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._thread = None
        if serial_port is not None:
            try:
                serial_port.close()
            except Exception:
                pass
        self._serial = None
        was_connected = self._connected.is_set()
        self._connected.clear()
        if was_connected:
            self._emit("EMG serial disconnected")

    def _read_loop(self) -> None:
        line_buffer = bytearray()
        received = 0
        window_start = self._clock_ns()
        try:
            while self._running.is_set():
                chunk = self._serial.read(256)
                if not chunk:
                    continue
                for value in chunk:
                    if value == 10:
                        line = line_buffer.decode("ascii", "replace")
                        sample = self.parse_text_line(
                            line,
                            int(getattr(self._config, "channel_count", 2)),
                            self._clock_ns(),
                        )
                        if sample is not None:
                            if self._sample_callback:
                                self._sample_callback(sample)
                            received += 1
                            now = self._clock_ns()
                            elapsed = now - window_start
                            if elapsed >= 1_000_000_000:
                                self.estimated_sample_rate_hz = received * 1e9 / elapsed
                                received = 0
                                window_start = now
                        elif line_buffer:
                            self.parse_errors += 1
                            if self.parse_errors % 50 == 1:
                                self._emit(f"EMG serial parse failed: {line}")
                        line_buffer.clear()
                    elif value != 13:
                        line_buffer.append(value)
                        if len(line_buffer) > 512:
                            line_buffer.clear()
                            self.parse_errors += 1
        except Exception as exc:
            if self._running.is_set():
                self._emit(f"EMG serial read failed: {exc}")
        finally:
            self._connected.clear()
            self._running.clear()

    def _emit(self, message: str) -> None:
        if self._status_callback:
            self._status_callback(message)


class EmgManager:
    """Own the disabled/real EMG lifecycle and expose one status/feature API."""

    def __init__(
        self,
        config: Any,
        ble_capture: Optional[BleGattCapture] = None,
        rpmsg_client: Optional[EmgRpmsgClient] = None,
        recorder: Optional[EmgRecorder] = None,
        serial_capture: Optional[SerialEmgCapture] = None,
        bluetooth_scanner: Optional[EmgBluetoothScanner] = None,
    ) -> None:
        self._config = config
        self._ble = ble_capture or BleGattCapture(config)
        self._rpmsg = rpmsg_client or EmgRpmsgClient(config)
        self._rpmsg.set_on_feature(self._publish_feature)
        self._rpmsg.set_on_status(self._handle_transport_status)
        self._recorder = recorder or EmgRecorder()
        self._serial = serial_capture or SerialEmgCapture(config)
        self._scanner = bluetooth_scanner or EmgBluetoothScanner()
        self._fusion = EmgFusionBuffer()
        self._status = EmgRuntimeStatus(
            enabled=bool(getattr(config, "enabled", False)),
            mode="real" if bool(getattr(config, "enabled", False)) else "disabled",
            capture_backend=str(getattr(config, "capture_backend", "serial")),
            device_profile=str(getattr(config, "ble_device_profile", "esp32_emg")),
        )
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._local_feature_active = False
        self._feature_callback: Optional[Callable[[EmgFeatureFrame], None]] = None
        self._status_callback: Optional[Callable[[EmgRuntimeStatus], None]] = None
        self._pending_values: List[int] = []
        self._pending_ts_ns = 0
        self._pending_seq = 0
        self._raw_waveform = self._new_waveform_buffers()
        self._filtered_waveform = self._new_waveform_buffers()
        self._signal_filters = self._new_signal_filters()

    def set_on_feature(self, callback) -> None:
        self._feature_callback = callback

    def set_on_status(self, callback) -> None:
        self._status_callback = callback

    def start(self) -> bool:
        if self._running.is_set():
            self._emit_status("EMG pipeline is already running")
            return True
        enabled = bool(getattr(self._config, "enabled", False))
        profile = str(getattr(self._config, "ble_device_profile", "esp32_emg")).lower()
        backend = str(getattr(self._config, "capture_backend", "serial")).lower()
        if backend == "bluez" and profile in ("ch579", "ch579_emg", "ch579_ads1292"):
            # The CH579 device has two ADC channels on air, but this application
            # intentionally retains EMG1 only.
            self._config.channel_count = 1
        with self._lock:
            self._status = EmgRuntimeStatus(
                enabled=enabled,
                running=False,
                mode="real" if enabled else "disabled",
                link_state="disabled",
                capture_backend=str(getattr(self._config, "capture_backend", "serial")),
                device_profile=str(getattr(self._config, "ble_device_profile", "esp32_emg")),
            )
        if not enabled:
            self._emit_status("EMG disabled")
            return True
        self._running.set()
        self._fusion.clear()
        with self._lock:
            # Settings can be changed after EmgManager construction. Recreate
            # the buffers at every start so the selected time window applies
            # to the next acquisition without restarting the application.
            self._raw_waveform = self._new_waveform_buffers()
            self._filtered_waveform = self._new_waveform_buffers()
            self._signal_filters = self._new_signal_filters()
        backend = str(getattr(self._config, "capture_backend", "serial")).lower()
        rpmsg_requested = bool(getattr(self._config, "rpmsg_enabled", True))
        rpmsg_connected = self._rpmsg.connect() if rpmsg_requested else False
        self._local_feature_active = not rpmsg_connected and bool(
            getattr(self._config, "local_feature_fallback", True)
        )
        if not rpmsg_connected and not self._local_feature_active:
            self._running.clear()
            self._set_failed("EMG real mode failed because RPMsg is unavailable")
            return False
        with self._lock:
            self._status.running = True
            self._status.rpmsg_connected = rpmsg_connected
            self._status.feature_backend = "rpmsg" if rpmsg_connected else "local"
            self._status.link_state = "real-connecting"
        if self._local_feature_active:
            reason = "disabled" if not rpmsg_requested else "unavailable"
            self._emit_status(
                f"EMG RPMsg {reason}; local feature processing fallback is active"
            )
        capture_started = (
            self._ble.start(self._handle_raw_sample, self._handle_transport_status)
            if backend == "bluez"
            else self._serial.start(self._handle_raw_sample, self._handle_transport_status)
        )
        if not capture_started:
            self._rpmsg.close()
            self._local_feature_active = False
            self._running.clear()
            self._set_failed(f"EMG {backend} backend failed to start")
            return False
        self._emit_status(f"EMG real {backend} pipeline started")
        return True

    def stop(self) -> None:
        self._running.clear()
        self._ble.stop()
        self._serial.stop()
        self._rpmsg.close()
        self._local_feature_active = False
        with self._lock:
            self._status.running = False
            self._status.ble_connected = False
            self._status.rpmsg_connected = False
            self._pending_values.clear()
        self._emit_status("EMG stopped")

    def start_recording(self, action_dir: str) -> bool:
        self._recorder.set_link_context(
            "real" if bool(getattr(self._config, "enabled", False)) else "disabled",
            str(getattr(self._config, "capture_backend", "serial")),
            bool(getattr(self._config, "strict_real_mode", True)),
        )
        ok = self._recorder.start(action_dir)
        with self._lock:
            self._status.recording = ok
        self._emit_status(
            f"EMG recording started: {action_dir}"
            if ok
            else f"EMG recording start failed: {action_dir}"
        )
        return ok

    def stop_recording(self) -> None:
        self._recorder.set_final_status(self.runtime_status())
        self._recorder.stop()
        with self._lock:
            self._status.recording = False
        self._emit_status("EMG recording stopped")

    def runtime_status(self) -> EmgRuntimeStatus:
        with self._lock:
            status = replace(self._status)
        status.ble_connected = self._ble.is_connected or self._serial.is_connected
        status.rpmsg_connected = self._rpmsg.is_connected
        status.invalid_payloads = self._ble.invalid_payloads
        status.dropped_packets = self._ble.dropped_packets
        status.duplicate_packets = self._ble.duplicate_packets
        status.out_of_order_packets = self._ble.out_of_order_packets
        status.ble_command_errors = self._ble.command_errors
        status.ble_status_timeouts = self._ble.status_timeouts
        status.invalid_feature_packets = self._rpmsg.invalid_feature_packets
        status.rpmsg_errors += int(getattr(self._rpmsg, "protocol_errors", 0))
        status.parse_errors = self._serial.parse_errors
        # 实际采样率估算：报告当前激活后端（BLE 或串口）的估算值。
        ble_rate = self._ble.estimated_sample_rate_hz
        if ble_rate > 0.0:
            status.estimated_sample_rate_hz = ble_rate
        else:
            status.estimated_sample_rate_hz = self._serial.estimated_sample_rate_hz
        return status

    def latest_feature(self) -> Optional[EmgFeatureFrame]:
        return self._fusion.latest()

    def recent_waveform(
        self, max_samples: Optional[int] = None
    ) -> Tuple[Tuple[int, ...], ...]:
        """Return the configured recent time window, downsampled for drawing."""
        return self.waveform_snapshot(max_samples)[0]

    def waveform_is_filtered(self) -> bool:
        return self._show_filtered_waveform()

    def waveform_snapshot(
        self, max_samples: Optional[int] = None
    ) -> Tuple[Tuple[Tuple[int, ...], ...], float]:
        """Return peak-preserving plot samples and their actual time span."""
        limit = max(
            200,
            min(
                4000,
                int(
                    max_samples
                    if max_samples is not None
                    else getattr(self._config, "plot_max_points", 1200)
                ),
            ),
        )
        channel_count = max(
            1, min(2, int(getattr(self._config, "channel_count", 1)))
        )
        window_ns = int(self._plot_window_seconds() * 1_000_000_000)
        with self._lock:
            waveform_buffers = (
                self._filtered_waveform
                if self._show_filtered_waveform()
                else self._raw_waveform
            )
            latest_ts_ns = max(
                (channel[-1][0] for channel in waveform_buffers[:channel_count] if channel),
                default=0,
            )
            cutoff_ns = latest_ts_ns - window_ns
            timed_channels = [
                [(timestamp_ns, value) for timestamp_ns, value in waveform_buffers[index]
                 if timestamp_ns >= cutoff_ns]
                for index in range(channel_count)
            ]
        earliest_ts_ns = min(
            (values[0][0] for values in timed_channels if values),
            default=latest_ts_ns,
        )
        sample_period = 1.0 / max(
            1, int(getattr(self._config, "sample_rate_hz", 1000))
        )
        duration_seconds = (
            min(
                self._plot_window_seconds(),
                max(0.0, (latest_ts_ns - earliest_ts_ns) / 1_000_000_000.0)
                + sample_period,
            )
            if latest_ts_ns else 0.0
        )
        return (
            tuple(
                self._downsample_waveform(
                    tuple(value for _timestamp_ns, value in values), limit
                )
                for values in timed_channels
            ),
            duration_seconds,
        )

    def waveform_duration_seconds(self) -> float:
        """Return the retained waveform duration without copying its samples."""
        channel_count = max(
            1, min(2, int(getattr(self._config, "channel_count", 1)))
        )
        with self._lock:
            waveform_buffers = (
                self._filtered_waveform
                if self._show_filtered_waveform()
                else self._raw_waveform
            )
            starts = [
                channel[0][0] for channel in waveform_buffers[:channel_count]
                if channel
            ]
            ends = [
                channel[-1][0] for channel in waveform_buffers[:channel_count]
                if channel
            ]
        if not starts or not ends:
            return 0.0
        sample_period = 1.0 / max(
            1, int(getattr(self._config, "sample_rate_hz", 1000))
        )
        return min(
            self._plot_window_seconds(),
            max(0.0, (max(ends) - min(starts)) / 1_000_000_000.0)
            + sample_period,
        )

    def _plot_window_seconds(self) -> int:
        return max(
            1, min(120, int(getattr(self._config, "plot_window_seconds", 20)))
        )

    def _new_waveform_buffers(self):
        sample_rate_hz = max(
            1, min(5000, int(getattr(self._config, "sample_rate_hz", 1000)))
        )
        capacity = max(
            600,
            min(600_000, sample_rate_hz * self._plot_window_seconds()),
        )
        return [deque(maxlen=capacity) for _ in range(2)]

    def _new_signal_filters(self):
        return [
            EmgSignalFilter(
                highpass_hz=float(getattr(self._config, "filter_highpass_hz", 10.0)),
                notch_hz=float(getattr(self._config, "filter_notch_hz", 50.0)),
                notch_q=float(getattr(self._config, "filter_notch_q", 30.0)),
            )
            for _ in range(2)
        ]

    def _filter_enabled(self) -> bool:
        profile = str(
            getattr(self._config, "ble_device_profile", "esp32_emg")
        ).lower()
        backend = str(getattr(self._config, "capture_backend", "serial")).lower()
        return (
            backend == "bluez"
            and profile in ("ch579", "ch579_emg", "ch579_ads1292")
            and bool(getattr(self._config, "signal_filter_enabled", True))
        )

    def _show_filtered_waveform(self) -> bool:
        return self._filter_enabled() and bool(
            getattr(self._config, "waveform_show_filtered", True)
        )

    @staticmethod
    def _downsample_waveform(values: Tuple[int, ...], limit: int) -> Tuple[int, ...]:
        """Reduce a long trace while retaining each bucket's extrema."""
        if len(values) <= limit:
            return values
        bucket_count = max(1, limit // 2)
        result = []
        for bucket in range(bucket_count):
            start = (bucket * len(values)) // bucket_count
            end = ((bucket + 1) * len(values)) // bucket_count
            segment = values[start:max(start + 1, end)]
            minimum = min(enumerate(segment), key=lambda item: item[1])
            maximum = max(enumerate(segment), key=lambda item: item[1])
            extrema = (minimum, maximum) if minimum[0] <= maximum[0] else (maximum, minimum)
            result.append(extrema[0][1])
            if extrema[1][0] != extrema[0][0]:
                result.append(extrema[1][1])
        return tuple(result[:limit])

    def nearest_feature(
        self, host_ts_ns: int, max_delta_ns: int = 300_000_000
    ) -> Optional[EmgFeatureFrame]:
        return self._fusion.nearest(host_ts_ns, max_delta_ns)

    def summary_for_interval(self, start_ns: int, end_ns: int) -> EmgIntervalSummary:
        return self._fusion.summary_for_interval(start_ns, end_ns)

    def scan_devices(self, seconds: int = 4) -> EmgBluetoothScanResult:
        return self._scanner.scan(seconds)

    def connect_ble(self, address_or_name_or_device_path: str) -> bool:
        value = str(address_or_name_or_device_path).strip()
        if not value:
            return False
        if value.startswith("/dev/") or value.upper().startswith("COM"):
            self._config.serial_device = value
        else:
            self._config.ble_address = value
        self._emit_status("EMG BLE selection updated; restart pipeline to apply")
        return True

    def disconnect_ble(self) -> None:
        self._serial.stop()
        self._ble.stop()
        with self._lock:
            self._status.ble_connected = False
        self._emit_status("EMG BLE disconnected")

    def _effective_sample_rate_hz(self) -> int:
        """组块时填给 CPU1 的采样率：优先用当前激活后端的实际估算值。

        BLE/串口后端各自维护 1 秒滑窗估算（``estimated_sample_rate_hz``），
        尚未估算出时退回配置默认值，避免以固定频率向 CPU1 报告。
        """
        backend = str(getattr(self._config, "capture_backend", "serial")).lower()
        if backend == "bluez":
            rate = getattr(self._ble, "estimated_sample_rate_hz", 0.0)
        else:
            rate = getattr(self._serial, "estimated_sample_rate_hz", 0.0)
        if rate and rate > 0.0:
            return max(1, int(round(rate)))
        return max(1, int(getattr(self._config, "sample_rate_hz", 1000)))

    def _handle_raw_sample(self, sample: EmgRawSample) -> None:
        chunk = None
        self._recorder.record_raw_sample(sample)
        processing_channels = sample.channels
        profile = str(getattr(self._config, "ble_device_profile", "esp32_emg")).lower()
        backend = str(getattr(self._config, "capture_backend", "serial")).lower()
        filtered_channels = tuple(int(value) for value in sample.channels)
        if self._filter_enabled():
            sample_rate_hz = self._effective_sample_rate_hz()
            filtered_channels = tuple(
                int(round(self._signal_filters[index].process(value, sample_rate_hz)))
                for index, value in enumerate(sample.channels[:2])
            )
        if backend == "bluez" and profile in ("ch579", "ch579_emg", "ch579_ads1292"):
            shift = max(0, min(23, int(getattr(self._config, "ch579_emg_shift_bits", 8))))
            processing_channels = tuple(
                int(value) >> shift for value in filtered_channels[:1]
            )
        with self._lock:
            self._status.raw_samples += 1
            for index, value in enumerate(sample.channels[:2]):
                self._raw_waveform[index].append((sample.host_ts_ns, int(value)))
                filtered_value = (
                    filtered_channels[index]
                    if index < len(filtered_channels)
                    else int(value)
                )
                self._filtered_waveform[index].append(
                    (sample.host_ts_ns, int(filtered_value))
                )
                cutoff_ns = (
                    sample.host_ts_ns
                    - self._plot_window_seconds() * 1_000_000_000
                )
                for waveform in (self._raw_waveform, self._filtered_waveform):
                    while waveform[index] and waveform[index][0][0] < cutoff_ns:
                        waveform[index].popleft()
            if (
                self._rpmsg.is_connected
                or self._local_feature_active
                or bool(getattr(self._config, "local_feature_fallback", True))
            ):
                channel_count = max(
                    1, min(EmgRpmsgProtocol.MAX_CHANNELS, int(getattr(self._config, "channel_count", 2)))
                )
                if not self._pending_values:
                    self._pending_ts_ns = sample.host_ts_ns
                    self._pending_seq = sample.packet_seq
                self._pending_values.extend(
                    processing_channels[index] if index < len(processing_channels) else 0
                    for index in range(channel_count)
                )
                target = max(
                    1,
                    min(
                        EmgRpmsgProtocol.MAX_RAW_SAMPLES,
                        int(getattr(self._config, "raw_chunk_samples", 25)),
                    ),
                )
                if len(self._pending_values) // channel_count >= target:
                    chunk = EmgRawChunk(
                        host_ts_ns=self._pending_ts_ns,
                        seq=self._pending_seq,
                        sample_rate_hz=self._effective_sample_rate_hz(),
                        channel_count=channel_count,
                        interleaved_samples=tuple(self._pending_values),
                    )
                    self._pending_values.clear()
        if chunk is not None:
            use_local = self._local_feature_active
            if (
                not use_local
                and not self._rpmsg.is_connected
                and bool(getattr(self._config, "local_feature_fallback", True))
            ):
                self._local_feature_active = True
                use_local = True
                with self._lock:
                    self._status.rpmsg_connected = False
                    self._status.feature_backend = "local"
                self._emit_status(
                    "EMG RPMsg disconnected; switched to local feature processing"
                )
            if not use_local and self._rpmsg.is_connected:
                if self._rpmsg.send_raw_chunk(chunk):
                    with self._lock:
                        self._status.raw_chunks += 1
                    return
                if bool(getattr(self._config, "local_feature_fallback", True)):
                    self._rpmsg.close()
                    self._local_feature_active = True
                    use_local = True
                    with self._lock:
                        self._status.rpmsg_connected = False
                        self._status.feature_backend = "local"
                        self._status.rpmsg_errors += 1
                    self._emit_status(
                        "EMG RPMsg link lost; switched to local feature processing"
                    )
            if use_local:
                frame = EmgFeatureProcessor.process(
                    chunk,
                    float(getattr(self._config, "active_threshold", 800.0)),
                    float(getattr(self._config, "noise_threshold", 15.0)),
                )
                with self._lock:
                    self._status.raw_chunks += 1
                self._publish_feature(frame)
            else:
                with self._lock:
                    self._status.rpmsg_errors += 1
                self._emit_status("EMG RPMsg raw chunk send failed")

    def _publish_feature(self, frame: EmgFeatureFrame) -> None:
        if not frame.valid:
            return
        self._fusion.push_feature(frame)
        self._recorder.record_feature_frame(frame)
        with self._lock:
            self._status.feature_frames += 1
            self._status.latest_feature = frame
        if self._feature_callback:
            self._feature_callback(frame)

    def _handle_transport_status(self, message: str) -> None:
        lowered = message.lower()
        with self._lock:
            self._status.ble_connected = self._ble.is_connected or self._serial.is_connected
            self._status.rpmsg_connected = self._rpmsg.is_connected
            if "streaming started" in lowered or (
                "serial connected" in lowered and self._rpmsg.is_connected
            ):
                self._status.link_state = "real-ok"
            elif any(word in lowered for word in ("failed", "timeout", "rejected", "without")):
                strict = bool(getattr(self._config, "strict_real_mode", True))
                self._status.link_state = "real-failed" if strict else "real-degraded"
        self._emit_status(message)

    def _set_failed(self, message: str) -> None:
        strict = bool(getattr(self._config, "strict_real_mode", True))
        with self._lock:
            self._status.running = False
            self._status.link_state = "real-failed" if strict else "real-degraded"
        self._emit_status(message)

    def _emit_status(self, message: str) -> None:
        with self._lock:
            self._status.message = message
            status = replace(self._status)
        if self._status_callback:
            self._status_callback(status)


@dataclass(frozen=True)
class _EmgDeviceSpec:
    device_id: str
    placement: str
    ble_address: str


class MultiEmgManager:
    """Aggregate several independent wearable EMG links into UI channels.

    A single-device configuration deliberately delegates to ``EmgManager`` so
    legacy RPMsg behaviour and file layout remain unchanged.  With two or more
    BLE devices each link uses local feature processing because the deployed
    CPU1 firmware exposes one RPMsg endpoint only.
    """

    MAX_DEVICES = 4

    def __init__(self, config: Any, manager_factory=None,
                 bluetooth_scanner: Optional[EmgBluetoothScanner] = None) -> None:
        self._config = config
        self._manager_factory = manager_factory or EmgManager
        self._scanner = bluetooth_scanner or EmgBluetoothScanner()
        self._managers: List[EmgManager] = []
        self._manager_configs: List[Any] = []
        self._specs: List[_EmgDeviceSpec] = []
        self._signature = None
        self._status_callback = None
        self._feature_callback = None
        self._recording_root: Optional[Path] = None
        self._recording_dirs: List[Path] = []
        self._last_message = ""
        self._lock = threading.RLock()
        self._ensure_managers()

    def _device_specs(self) -> List[_EmgDeviceSpec]:
        backend = str(getattr(self._config, "capture_backend", "serial")).lower()
        requested = max(
            1, min(self.MAX_DEVICES, int(getattr(self._config, "device_count", 1)))
        )
        if backend != "bluez":
            requested = 1
        raw_devices = list(getattr(self._config, "devices", []) or [])
        specs = []
        for index in range(requested):
            raw = raw_devices[index] if index < len(raw_devices) else None
            if isinstance(raw, dict):
                enabled = bool(raw.get("enabled", True))
                device_id = str(raw.get("device_id", f"emg_{index + 1}"))
                placement = str(raw.get("placement", f"部位 {index + 1}"))
                address = str(raw.get("ble_address", ""))
            elif raw is not None:
                enabled = bool(getattr(raw, "enabled", True))
                device_id = str(getattr(raw, "device_id", f"emg_{index + 1}"))
                placement = str(getattr(raw, "placement", f"部位 {index + 1}"))
                address = str(getattr(raw, "ble_address", ""))
            else:
                enabled = True
                device_id = f"emg_{index + 1}"
                placement = f"部位 {index + 1}"
                address = ""
            if not enabled:
                continue
            if index == 0 and not address.strip():
                address = str(getattr(self._config, "ble_address", ""))
            specs.append(_EmgDeviceSpec(
                device_id.strip() or f"emg_{index + 1}",
                placement.strip() or f"部位 {index + 1}",
                address.strip(),
            ))
        return specs

    def _ensure_managers(self) -> None:
        specs = self._device_specs()
        signature = (
            str(getattr(self._config, "capture_backend", "serial")),
            str(getattr(self._config, "ble_device_profile", "esp32_emg")),
            tuple((item.device_id, item.placement, item.ble_address) for item in specs),
        )
        with self._lock:
            if signature == self._signature and self._managers:
                return
            if any(manager.runtime_status().running for manager in self._managers):
                return
            managers = []
            child_configs = []
            for spec in specs:
                child = copy.deepcopy(self._config)
                child.device_count = 1
                child.devices = []
                child.ble_address = spec.ble_address
                if len(specs) > 1:
                    child.rpmsg_enabled = False
                    child.local_feature_fallback = True
                manager = self._manager_factory(child)
                manager.set_on_status(
                    lambda _status, device_id=spec.device_id:
                    self._on_child_status(device_id)
                )
                manager.set_on_feature(
                    lambda _frame, device_id=spec.device_id:
                    self._on_child_feature(device_id)
                )
                managers.append(manager)
                child_configs.append(child)
            self._specs = specs
            self._managers = managers
            self._manager_configs = child_configs
            self._signature = signature

    def set_on_feature(self, callback) -> None:
        self._feature_callback = callback

    def set_on_status(self, callback) -> None:
        self._status_callback = callback

    def start(self) -> bool:
        self._ensure_managers()
        self._last_message = ""
        if not bool(getattr(self._config, "enabled", False)):
            self._emit_status()
            return True
        if not self._managers:
            self._emit_status("未配置肌电设备")
            return False
        backend = str(getattr(self._config, "capture_backend", "serial")).lower()
        if backend == "bluez":
            addresses = [item.ble_address.upper() for item in self._specs]
            if any(not address for address in addresses):
                self._emit_status("存在未选择蓝牙设备的肌电部位")
                return False
            if len(addresses) != len(set(addresses)):
                self._emit_status("多个肌电部位不能选择同一个蓝牙设备")
                return False

        # The Phytium board's BlueZ controller can discover multiple devices,
        # but simultaneous GATT negotiation made one CH579 link receive only a
        # few samples and then hit its startup timeout.  Complete each device's
        # first-frame handshake before opening the next link.  Established
        # streams continue concurrently after this short staged startup.
        results = []
        settle_seconds = max(
            0.0,
            min(
                3.0,
                int(getattr(self._config, "ble_multi_connect_delay_ms", 800))
                / 1000.0,
            ),
        )
        for index, manager in enumerate(self._managers):
            try:
                result = bool(manager.start())
            except Exception:
                result = False
            results.append(result)
            if result and index + 1 < len(self._managers) and settle_seconds > 0.0:
                time.sleep(settle_seconds)

        successes = sum(bool(value) for value in results)
        strict = bool(getattr(self._config, "strict_real_mode", False))
        if successes == 0 or (strict and successes != len(results)):
            self.stop()
            self._emit_status(
                f"肌电设备连接失败：{successes}/{len(results)} 台已连接"
            )
            return False
        self._emit_status()
        return True

    def stop(self) -> None:
        threads = [
            threading.Thread(
                target=manager.stop,
                name=f"emg-device-stop-{index + 1}", daemon=True,
            )
            for index, manager in enumerate(self._managers)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20.0)
        self._emit_status("EMG stopped")

    def start_recording(self, action_dir: str) -> bool:
        self._ensure_managers()
        if len(self._managers) <= 1:
            return bool(self._managers and self._managers[0].start_recording(action_dir))
        root = Path(action_dir)
        try:
            root.mkdir(parents=True, exist_ok=True)
            device_root = root / "emg_devices"
            device_root.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False
        started = []
        directories = []
        for index, (spec, manager) in enumerate(zip(self._specs, self._managers)):
            safe = re.sub(r"[^0-9A-Za-z_-]+", "_", spec.placement).strip("_")
            directory = device_root / f"{index + 1:02d}_{safe or spec.device_id}"
            if not manager.start_recording(str(directory)):
                for previous in started:
                    previous.stop_recording()
                return False
            started.append(manager)
            directories.append(directory)
        self._recording_root = root
        self._recording_dirs = directories
        manifest = {
            "version": 1,
            "devices": [
                {
                    "device_id": spec.device_id,
                    "placement": spec.placement,
                    "ble_address": spec.ble_address,
                    "directory": str(directory.relative_to(root)),
                }
                for spec, directory in zip(self._specs, directories)
            ],
        }
        try:
            (root / "emg_devices.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            pass
        return True

    def stop_recording(self) -> None:
        if len(self._managers) <= 1:
            if self._managers:
                self._managers[0].stop_recording()
            return
        for manager in self._managers:
            manager.stop_recording()
        self._write_aggregate_summary()
        self._recording_root = None
        self._recording_dirs = []

    def _write_aggregate_summary(self) -> None:
        if self._recording_root is None:
            return
        device_summaries = []
        for spec, directory in zip(self._specs, self._recording_dirs):
            try:
                summary = json.loads(
                    (directory / "emg_summary.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                summary = {}
            summary["device_id"] = spec.device_id
            summary["placement"] = spec.placement
            device_summaries.append(summary)
        weights = [max(0, int(item.get("feature_rows", 0) or 0)) for item in device_summaries]
        total_weight = sum(weights)

        def weighted(key: str) -> float:
            if total_weight:
                return sum(
                    float(item.get(key, 0.0) or 0.0) * weight
                    for item, weight in zip(device_summaries, weights)
                ) / total_weight
            return 0.0

        aggregate = {
            "source_mode": "real",
            "capture_backend": str(getattr(self._config, "capture_backend", "bluez")),
            "device_profile": str(getattr(self._config, "ble_device_profile", "unknown")),
            "feature_backend": "local-multi",
            "device_count": len(device_summaries),
            "devices": device_summaries,
            "raw_rows": sum(int(item.get("raw_rows", 0) or 0) for item in device_summaries),
            "feature_rows": total_weight,
            "feature_frames": sum(int(item.get("feature_frames", 0) or 0) for item in device_summaries),
            "active_ratio": weighted("active_ratio"),
            "fatigue_ratio": weighted("fatigue_ratio"),
            "tremor_ratio": weighted("tremor_ratio"),
            "avg_rms": weighted("avg_rms"),
            "max_rms": max(
                (float(item.get("max_rms", 0.0) or 0.0) for item in device_summaries),
                default=0.0,
            ),
            "avg_fatigue_index": weighted("avg_fatigue_index"),
            "link_state": self.runtime_status().link_state,
        }
        try:
            (self._recording_root / "emg_summary.json").write_text(
                json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    def runtime_status(self) -> EmgRuntimeStatus:
        self._ensure_managers()
        statuses = [manager.runtime_status() for manager in self._managers]
        connected_flags = tuple(status.ble_connected for status in statuses)
        connected = sum(connected_flags)
        total = len(statuses)
        running = any(status.running for status in statuses)
        all_connected = bool(total) and connected == total
        partial = 0 < connected < total
        if not bool(getattr(self._config, "enabled", False)):
            message = "EMG disabled"
            link_state = "disabled"
        elif all_connected:
            message = f"{connected}/{total} 台肌电设备已连接"
            link_state = "real-ok"
        elif partial:
            waiting = "、".join(
                spec.placement for spec, ready in zip(self._specs, connected_flags)
                if not ready
            )
            message = f"{connected}/{total} 台已连接；等待：{waiting}"
            link_state = "real-degraded"
        elif running:
            message = f"正在连接 {total} 台肌电设备"
            link_state = "real-connecting"
        else:
            child_errors = [status.message for status in statuses if status.message]
            message = (
                self._last_message
                or (child_errors[0] if total == 1 and child_errors else "肌电设备未连接")
            )
            link_state = "real-failed" if child_errors else "disabled"
        aggregate = EmgRuntimeStatus(
            enabled=bool(getattr(self._config, "enabled", False)),
            running=running,
            ble_connected=all_connected,
            rpmsg_connected=bool(total == 1 and statuses and statuses[0].rpmsg_connected),
            recording=any(status.recording for status in statuses),
            mode="real" if bool(getattr(self._config, "enabled", False)) else "disabled",
            link_state=link_state,
            capture_backend=str(getattr(self._config, "capture_backend", "serial")),
            device_profile=str(getattr(self._config, "ble_device_profile", "esp32_emg")),
            feature_backend=(
                "local-multi" if total > 1
                else (statuses[0].feature_backend if statuses else "disabled")
            ),
            message=message,
            configured_devices=total,
            connected_devices=connected,
            device_labels=tuple(spec.placement for spec in self._specs),
            device_connected=connected_flags,
            device_messages=tuple(status.message for status in statuses),
        )
        for name in (
            "raw_samples", "raw_chunks", "feature_frames", "parse_errors",
            "invalid_payloads", "dropped_packets", "duplicate_packets",
            "out_of_order_packets", "rpmsg_errors", "invalid_feature_packets",
            "ble_command_errors", "ble_status_timeouts",
        ):
            setattr(aggregate, name, sum(int(getattr(item, name, 0)) for item in statuses))
        rates = [float(status.estimated_sample_rate_hz or 0.0) for status in statuses]
        aggregate.estimated_sample_rate_hz = max(rates, default=0.0)
        aggregate.latest_feature = self.latest_feature()
        return aggregate

    def latest_feature(self) -> Optional[EmgFeatureFrame]:
        return self._combine_features(lambda manager: manager.latest_feature())

    def nearest_feature(
        self, host_ts_ns: int, max_delta_ns: int = 300_000_000
    ) -> Optional[EmgFeatureFrame]:
        return self._combine_features(
            lambda manager: manager.nearest_feature(host_ts_ns, max_delta_ns)
        )

    def _combine_features(self, getter) -> Optional[EmgFeatureFrame]:
        frames = [getter(manager) for manager in self._managers]
        if not any(frame is not None for frame in frames):
            return None
        channels = []
        channel_index = 0
        for config, frame in zip(self._manager_configs, frames):
            expected = self._expected_channels(config)
            available = tuple(frame.channels) if frame is not None else ()
            for local_index in range(expected):
                if local_index < len(available):
                    channels.append(replace(available[local_index], channel=channel_index))
                else:
                    channels.append(EmgChannelFeature(channel_index, valid=False))
                channel_index += 1
        available_frames = [frame for frame in frames if frame is not None]
        return EmgFeatureFrame(
            host_ts_ns=max(frame.host_ts_ns for frame in available_frames),
            seq=max(frame.seq for frame in available_frames),
            sample_rate_hz=max(frame.sample_rate_hz for frame in available_frames),
            channels=tuple(channels),
        )

    def recent_waveform(
        self, max_samples: Optional[int] = None
    ) -> Tuple[Tuple[int, ...], ...]:
        return self.waveform_snapshot(max_samples)[0]

    def waveform_is_filtered(self) -> bool:
        return bool(self._managers) and all(
            manager.waveform_is_filtered() for manager in self._managers
        )

    def waveform_snapshot(
        self, max_samples: Optional[int] = None
    ) -> Tuple[Tuple[Tuple[int, ...], ...], float]:
        channels = []
        durations = []
        for config, manager in zip(self._manager_configs, self._managers):
            waveform, duration = manager.waveform_snapshot(max_samples)
            expected = self._expected_channels(config)
            for index in range(expected):
                channels.append(waveform[index] if index < len(waveform) else ())
                durations.append(duration if index < len(waveform) else 0.0)
        return tuple(channels), max(durations, default=0.0)

    def waveform_metadata(self) -> Tuple[Tuple[str, ...], Tuple[int, ...], Tuple[float, ...], Tuple[bool, ...]]:
        labels = []
        rates = []
        durations = []
        connected = []
        statuses = [manager.runtime_status() for manager in self._managers]
        for spec, config, manager, status in zip(
            self._specs, self._manager_configs, self._managers, statuses
        ):
            duration_query = getattr(manager, "waveform_duration_seconds", None)
            if callable(duration_query):
                duration = float(duration_query())
            else:
                # Compatibility for injected test/legacy managers. Production
                # EmgManager uses the O(1) duration query above.
                _waveform, duration = manager.waveform_snapshot()
            expected = self._expected_channels(config)
            rate = int(round(status.estimated_sample_rate_hz or 0.0))
            if rate <= 0 and duration > 0.0:
                rate = int(getattr(config, "sample_rate_hz", 0) or 0)
            for index in range(expected):
                labels.append(
                    spec.placement if expected == 1
                    else f"{spec.placement} EMG{index + 1}"
                )
                rates.append(rate)
                durations.append(duration if status.ble_connected else 0.0)
                connected.append(bool(status.ble_connected))
        return tuple(labels), tuple(rates), tuple(durations), tuple(connected)

    def channel_labels(self) -> Tuple[str, ...]:
        return self.waveform_metadata()[0]

    def summary_for_interval(self, start_ns: int, end_ns: int) -> EmgIntervalSummary:
        summaries = [
            manager.summary_for_interval(start_ns, end_ns)
            for manager in self._managers
        ]
        observations = sum(item.channel_observations for item in summaries)
        if observations <= 0:
            return EmgIntervalSummary(
                frame_count=sum(item.frame_count for item in summaries)
            )
        return EmgIntervalSummary(
            frame_count=sum(item.frame_count for item in summaries),
            channel_observations=observations,
            active_ratio=sum(item.active_ratio * item.channel_observations for item in summaries) / observations,
            fatigue_ratio=sum(item.fatigue_ratio * item.channel_observations for item in summaries) / observations,
            tremor_ratio=sum(item.tremor_ratio * item.channel_observations for item in summaries) / observations,
            avg_rms=sum(item.avg_rms * item.channel_observations for item in summaries) / observations,
            max_rms=max((item.max_rms for item in summaries), default=0.0),
            avg_fatigue_index=sum(
                item.avg_fatigue_index * item.channel_observations for item in summaries
            ) / observations,
            dominant_state=max(
                summaries, key=lambda item: item.channel_observations
            ).dominant_state,
        )

    def scan_devices(self, seconds: int = 4) -> EmgBluetoothScanResult:
        return self._scanner.scan(seconds)

    def connect_ble(self, address_or_name_or_device_path: str) -> bool:
        value = str(address_or_name_or_device_path).strip()
        if not value:
            return False
        self._config.ble_address = value
        devices = list(getattr(self._config, "devices", []) or [])
        if devices:
            if isinstance(devices[0], dict):
                devices[0]["ble_address"] = value
            else:
                devices[0].ble_address = value
        self._signature = None
        return True

    def disconnect_ble(self) -> None:
        self.stop()

    @staticmethod
    def _expected_channels(config: Any) -> int:
        profile = str(getattr(config, "ble_device_profile", "esp32_emg")).lower()
        if profile in ("ch579", "ch579_emg", "ch579_ads1292"):
            return 1
        return max(1, min(2, int(getattr(config, "channel_count", 1))))

    def _on_child_status(self, _device_id: str) -> None:
        self._emit_status()

    def _on_child_feature(self, _device_id: str) -> None:
        if self._feature_callback:
            frame = self.latest_feature()
            if frame is not None:
                self._feature_callback(frame)

    def _emit_status(self, message: str = "") -> None:
        if message:
            self._last_message = message
        if not self._status_callback:
            return
        status = self.runtime_status()
        if message:
            status.message = message
        self._status_callback(status)


__all__ = [
    "BleGattCapture",
    "BleSequenceResult",
    "Ch579EmgImuNotifyParser",
    "EmgSignalFilter",
    "EmgBleNotifyParser",
    "EmgChannelFeature",
    "EmgFeatureFrame",
    "EmgImuSample",
    "EmgManager",
    "MultiEmgManager",
    "EmgMuscleState",
    "EmgRawSample",
    "EmgRawChunk",
    "EmgRpmsgClient",
    "EmgRpmsgError",
    "EmgRpmsgProtocol",
    "EmgRuntimeStatus",
    "SerialEmgCapture",
]
