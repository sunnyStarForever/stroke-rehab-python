import struct
import sys
import csv
import json
import math
import tempfile
import time
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

from rehab_engine import EmgConfig, EmgDeviceConfig
from rehab_engine.emg import (
    BleGattCapture,
    Ch579EmgImuNotifyParser,
    EmgBleNotifyParser,
    EmgChannelFeature,
    EmgFeatureFrame,
    EmgFeatureProcessor,
    EmgFusionBuffer,
    EmgBluetoothDevice,
    EmgBluetoothScanResult,
    EmgManager,
    MultiEmgManager,
    EmgImuSample,
    EmgMuscleState,
    EmgRawSample,
    EmgRawChunk,
    EmgRpmsgClient,
    EmgRpmsgProtocol,
    SerialEmgCapture,
    EmgRuntimeStatus,
    EmgSignalFilter,
)
from rehab_engine.recorder import EmgRecorder


def _payload(sequence=7):
    values = []
    for index in range(25):
        values.extend((index * 10, -index * 10))
    return struct.pack("<I50i", sequence, *values)


def _int24(value):
    return int(value).to_bytes(3, byteorder="big", signed=True)


def _ch579_frame(emg1=0x123400, emg2=-123, trailer=b"\x01\x02\x03\x04\x05\x06"):
    return (
        b"\xaa\xaa"
        + struct.pack(">6h", 1, -2, 3, -4, 5, -6)
        + _int24(emg1)
        + _int24(emg2)
        + trailer
    )


class EmgBleNotifyParserTests(unittest.TestCase):
    def test_parses_original_204_byte_layout_and_timestamps(self):
        parser = EmgBleNotifyParser()
        parsed = parser.parse(_payload(42), 1_000_000_000, 1000)
        self.assertIsNotNone(parsed)
        samples, sequence = parsed
        self.assertEqual(sequence, 42)
        self.assertEqual(len(samples), 25)
        self.assertEqual(samples[0].host_ts_ns, 976_000_000)
        self.assertEqual(samples[-1].host_ts_ns, 1_000_000_000)
        self.assertEqual(samples[9].channels, (90, -90))

    def test_rejects_wrong_size_and_tracks_sequence_semantics(self):
        parser = EmgBleNotifyParser()
        self.assertIsNone(parser.parse(b"bad", 1, 1000))
        self.assertTrue(parser.observe_sequence(0xFFFFFFFE).accepted)
        wrapped = parser.observe_sequence(1)
        self.assertTrue(wrapped.accepted)
        self.assertEqual(wrapped.dropped, 2)
        self.assertTrue(parser.observe_sequence(1).duplicate)
        self.assertTrue(parser.observe_sequence(0).out_of_order)


class Ch579EmgImuNotifyParserTests(unittest.TestCase):
    def test_reassembles_stream_keeps_only_emg1_and_optionally_attaches_imu(self):
        parser = Ch579EmgImuNotifyParser()
        first = _ch579_frame(0x123400, -900)
        second = _ch579_frame(-256, 700, b"ABCDEF")
        self.assertEqual(parser.feed(b"noise" + first[:9], 900_000_000, 1000), [])
        samples = parser.feed(
            first[9:] + second,
            1_000_000_000,
            1000,
            include_imu=True,
        )
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0].channels, (0x123400,))
        self.assertEqual(samples[1].channels, (-256,))
        self.assertEqual(samples[0].host_ts_ns, 999_000_000)
        self.assertEqual(samples[1].host_ts_ns, 1_000_000_000)
        self.assertEqual(samples[0].imu.gyro, (1, -2, 3))
        self.assertEqual(samples[0].imu.accel, (-4, 5, -6))
        self.assertEqual(samples[1].imu.trailer, b"ABCDEF")
        self.assertGreaterEqual(parser.discarded_bytes, 5)

    def test_imu_can_be_discarded_without_changing_emg(self):
        parser = Ch579EmgImuNotifyParser()
        samples = parser.feed(
            _ch579_frame(32767, -32768),
            1_000_000_000,
            1000,
            include_imu=False,
        )
        self.assertEqual(samples[0].channels, (32767,))
        self.assertIsNone(samples[0].imu)

    def test_matches_reference_parser_at_signed_int24_limits(self):
        parser = Ch579EmgImuNotifyParser()
        stream = _ch579_frame(-8388608, 123) + _ch579_frame(8388607, -456)
        # Exercise splits inside the AA AA header, IMU block and EMG1 value.
        samples = []
        offset = 0
        for size in (1, 8, 7, 13, len(stream)):
            chunk = stream[offset:offset + size]
            offset += len(chunk)
            samples.extend(parser.feed(chunk, 2_000_000_000, 1000, include_imu=True))
        self.assertEqual([sample.channels[0] for sample in samples], [-8388608, 8388607])
        self.assertEqual(samples[0].imu.gyro, (1, -2, 3))
        self.assertEqual(samples[1].imu.accel, (-4, 5, -6))
        self.assertEqual(parser.discarded_bytes, 0)

    def test_timestamps_stay_monotonic_when_estimated_rate_changes(self):
        parser = Ch579EmgImuNotifyParser()
        first = parser.feed(
            _ch579_frame(1) + _ch579_frame(2),
            1_000_000_000,
            1000,
        )
        second = parser.feed(
            _ch579_frame(3) + _ch579_frame(4),
            1_001_000_000,
            400,
        )
        timestamps = [sample.host_ts_ns for sample in first + second]
        self.assertTrue(all(b > a for a, b in zip(timestamps, timestamps[1:])))
        self.assertEqual(timestamps[-1], 1_001_000_000)


class EmgSignalFilterTests(unittest.TestCase):
    def test_constant_electrode_offset_is_removed_without_startup_impulse(self):
        signal_filter = EmgSignalFilter(10.0, 50.0, 30.0)
        values = [signal_filter.process(250_000, 400) for _ in range(800)]
        self.assertEqual(values[0], 0.0)
        self.assertLess(max(abs(value) for value in values[-100:]), 1.0)

    def test_50hz_notch_attenuates_mains_component(self):
        signal_filter = EmgSignalFilter(10.0, 50.0, 30.0)
        source = [
            10_000.0 * math.sin(2.0 * math.pi * 50.0 * index / 400.0)
            for index in range(2400)
        ]
        filtered = [
            signal_filter.process(round(value), 400) for value in source
        ]
        source_rms = math.sqrt(sum(value * value for value in source[-400:]) / 400)
        filtered_rms = math.sqrt(
            sum(value * value for value in filtered[-400:]) / 400
        )
        self.assertLess(filtered_rms, source_rms * 0.2)


class EmgRpmsgProtocolTests(unittest.TestCase):
    def test_config_and_raw_chunk_match_cpu1_v1_contract(self):
        config = EmgConfig(
            raw_chunk_samples=25,
            channel_count=2,
            active_threshold=800.0,
            noise_threshold=15.0,
        )
        config_packet = EmgRpmsgProtocol.pack_config(config)
        self.assertEqual(EmgRpmsgProtocol.HEADER.size, 32)
        self.assertEqual(len(config_packet), 48)
        self.assertEqual(config_packet[:4], b"EMG1")
        self.assertEqual(
            config_packet.hex(),
            "454d47310100200003003000000000000000000000000000"
            "e8030000020000000000484400007041c800190000000000",
        )
        header = EmgRpmsgProtocol.HEADER.unpack_from(config_packet)
        self.assertEqual(header[:5], (
            EmgRpmsgProtocol.MAGIC, 1, 32,
            EmgRpmsgProtocol.CONFIG_MESSAGE, 48))

        values = tuple(range(48)) + (99999, -99999)
        chunk = EmgRawChunk(123456, 8, 1000, 2, values)
        raw_packet = EmgRpmsgProtocol.pack_raw_chunk(chunk)
        self.assertIsNotNone(raw_packet)
        self.assertEqual(len(raw_packet), 164)
        header = EmgRpmsgProtocol.HEADER.unpack_from(raw_packet)
        self.assertEqual(header[3], EmgRpmsgProtocol.RAW_CHUNK)
        self.assertEqual(header[4], 164)
        sample_count, scalar_count = EmgRpmsgProtocol.RAW_PREFIX.unpack_from(
            raw_packet, EmgRpmsgProtocol.HEADER.size)
        self.assertEqual((sample_count, scalar_count), (25, 50))
        samples = EmgRpmsgProtocol.RAW_SAMPLES.unpack_from(
            raw_packet, EmgRpmsgProtocol.HEADER.size + 4)
        self.assertEqual(samples[48:50], (32767, -32768))
        self.assertEqual(samples[50:], (0,) * 14)

    def test_feature_packet_validation_preserves_fields(self):
        payload = EmgRpmsgProtocol.FEATURE_PREFIX.pack(200, 2) + b"".join((
            EmgRpmsgProtocol.CHANNEL_FEATURE.pack(10.0, 0.2, 0.3, 7, 1, 1, 9.0),
            EmgRpmsgProtocol.CHANNEL_FEATURE.pack(20.0, 0.3, 0.4, 8, 3, 1, 18.0),
            EmgRpmsgProtocol.CHANNEL_FEATURE.pack(0, 0, 0, 0, 0, 0, 0),
            EmgRpmsgProtocol.CHANNEL_FEATURE.pack(0, 0, 0, 0, 0, 0, 0),
        ))
        packet = EmgRpmsgProtocol._header(
            EmgRpmsgProtocol.FEATURE,
            seq=77,
            host_ts_ns=123456,
            sample_rate_hz=1000,
            channel_count=2,
            total_size=EmgRpmsgProtocol.HEADER.size + len(payload),
        ) + payload
        frame = EmgRpmsgProtocol.parse_feature(packet)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.seq, 77)
        self.assertEqual(frame.channels[1].state, EmgMuscleState.FATIGUE)
        self.assertEqual(frame.channels[1].zcr, 8.0)
        self.assertEqual(frame.channels[1].envelope_mean, 18.0)
        self.assertIsNone(EmgRpmsgProtocol.parse_feature(packet[:-1]))

    def test_heartbeat_ack_and_cpu1_error_are_distinguished(self):
        heartbeat_payload = EmgRpmsgProtocol.HEARTBEAT.pack(
            123, EmgRpmsgProtocol.CONFIG_ACK_FLAGS)
        heartbeat = EmgRpmsgProtocol._header(
            EmgRpmsgProtocol.HEARTBEAT_MESSAGE,
            total_size=EmgRpmsgProtocol.HEADER.size + len(heartbeat_payload),
        ) + heartbeat_payload
        self.assertEqual(
            EmgRpmsgProtocol.parse_heartbeat(heartbeat),
            EmgRpmsgProtocol.CONFIG_ACK_FLAGS)

        error_payload = EmgRpmsgProtocol.ERROR.pack(
            2, 32, b"bad config packet".ljust(48, b"\0"))
        error_packet = EmgRpmsgProtocol._header(
            EmgRpmsgProtocol.ERROR_MESSAGE, seq=9, host_ts_ns=10,
            total_size=EmgRpmsgProtocol.HEADER.size + len(error_payload),
        ) + error_payload
        error = EmgRpmsgProtocol.parse_error(error_packet)
        self.assertEqual((error.error_code, error.detail), (2, 32))
        self.assertEqual(error.message, "bad config packet")

    def test_v1_bounds_and_header_corruption_are_rejected(self):
        self.assertIsNone(EmgRpmsgProtocol.pack_raw_chunk(
            EmgRawChunk(1, 1, 1000, 4, tuple(range(68)))))
        self.assertIsNone(EmgRpmsgProtocol.pack_raw_chunk(
            EmgRawChunk(1, 1, 1000, 0, (1,))))
        packet = bytearray(EmgRpmsgProtocol.pack_config(EmgConfig()))
        packet[4:6] = struct.pack("<H", 2)
        self.assertIsNone(EmgRpmsgProtocol.unpack_header(packet))


class EmgRpmsgClientHandshakeTests(unittest.TestCase):
    @staticmethod
    def _heartbeat():
        payload = EmgRpmsgProtocol.HEARTBEAT.pack(
            1, EmgRpmsgProtocol.CONFIG_ACK_FLAGS)
        return EmgRpmsgProtocol._header(
            EmgRpmsgProtocol.HEARTBEAT_MESSAGE,
            total_size=EmgRpmsgProtocol.HEADER.size + len(payload),
        ) + payload

    @staticmethod
    def _error():
        payload = EmgRpmsgProtocol.ERROR.pack(
            2, 32, b"bad config packet".ljust(48, b"\0"))
        return EmgRpmsgProtocol._header(
            EmgRpmsgProtocol.ERROR_MESSAGE,
            total_size=EmgRpmsgProtocol.HEADER.size + len(payload),
        ) + payload

    def _connect_with_packets(self, packets, timeout_ms=100):
        config = EmgConfig()
        config.rpmsg_config_timeout_ms = timeout_ms
        client = EmgRpmsgClient(config)
        statuses = []
        client.set_on_status(statuses.append)
        queue = list(packets)

        class Poller:
            def register(self, *_args):
                pass

            def poll(self, _timeout):
                if queue:
                    return [(11, 1)]
                time.sleep(0.002)
                return []

        def read(_fd, _size):
            return queue.pop(0)

        fcntl = SimpleNamespace(ioctl=lambda *_args: 0)
        patches = (
            mock.patch("rehab_engine.emg.os.name", "posix"),
            mock.patch("rehab_engine.emg.os.path.exists", return_value=True),
            mock.patch("rehab_engine.emg.os.open", side_effect=[10, 11]),
            mock.patch("rehab_engine.emg.os.write", side_effect=lambda _fd, data: len(data)),
            mock.patch("rehab_engine.emg.os.read", side_effect=read),
            mock.patch("rehab_engine.emg.os.close"),
            mock.patch("rehab_engine.emg.select.poll", return_value=Poller(), create=True),
            mock.patch("rehab_engine.emg.os.O_NONBLOCK", 0, create=True),
            mock.patch("rehab_engine.emg.select.POLLIN", 1, create=True),
            mock.patch.dict(sys.modules, {"fcntl": fcntl}),
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patches[5], patches[6], patches[7], patches[8], patches[9]:
            result = client.connect()
            ready = client.is_connected
            errors = client.protocol_errors
            client.close()
        return result, ready, errors, statuses

    def test_config_ack_is_required_before_client_is_ready(self):
        result, ready, errors, statuses = self._connect_with_packets(
            [self._heartbeat()])
        self.assertTrue(result)
        self.assertTrue(ready)
        self.assertEqual(errors, 0)
        self.assertTrue(any("CONFIG ACK received" in item for item in statuses))

    def test_config_timeout_and_cpu1_error_fail_connection(self):
        result, ready, _errors, statuses = self._connect_with_packets([], 20)
        self.assertFalse(result)
        self.assertFalse(ready)
        self.assertTrue(any("ACK timeout" in item for item in statuses))

        result, ready, errors, statuses = self._connect_with_packets([self._error()])
        self.assertFalse(result)
        self.assertFalse(ready)
        self.assertEqual(errors, 1)
        self.assertTrue(any("code=2" in item for item in statuses))

    def test_write_disconnect_clears_ready_and_rejects_out_of_bounds_chunk(self):
        client = EmgRpmsgClient(EmgConfig())
        client._data_fd = 11
        client._endpoint_open = True
        client._connected.set()
        statuses = []
        client.set_on_status(statuses.append)
        with mock.patch("rehab_engine.emg.os.write", side_effect=OSError("gone")):
            self.assertFalse(client.send_raw_chunk(
                EmgRawChunk(1, 1, 1000, 2, (1, 2))))
        self.assertFalse(client.is_connected)
        self.assertTrue(any("write failed" in item for item in statuses))
        self.assertFalse(client.send_raw_chunk(
            EmgRawChunk(1, 2, 1000, 4, tuple(range(68)))))


@dataclass
class _Device:
    name: str = "ESP32_EMG_TEST"
    address: str = "AA:BB:CC:DD:EE:FF"


class _Scanner:
    @staticmethod
    async def discover(timeout=4.0):
        return [_Device()]

    @staticmethod
    async def find_device_by_address(address, timeout=4.0):
        device = _Device()
        return device if device.address.upper() == str(address).upper() else None


class _MissingScanner:
    calls = []

    @classmethod
    async def find_device_by_address(cls, address, timeout=4.0):
        cls.calls.append((address, timeout))
        return None


class _Client:
    instances = []

    def __init__(self, target):
        self.target = target
        self.callbacks = {}
        self.commands = []
        self.__class__.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def start_notify(self, uuid, callback):
        self.callbacks[uuid] = callback

    async def stop_notify(self, uuid):
        self.callbacks.pop(uuid, None)

    async def write_gatt_char(self, uuid, value, response=True):
        self.commands.append(bytes(value))
        config = self.config
        status = self.callbacks[config.ble_status_tx_uuid]
        if value == b"START_EMG":
            status(1, bytearray(b"EMG_START_OK"))
            self.callbacks[config.ble_notify_char_uuid](2, bytearray(_payload(9)))
        elif value == b"STOP_EMG":
            status(1, bytearray(b"EMG_STOP_OK"))


class _Ch579Client:
    instances = []

    def __init__(self, target):
        self.target = target
        self.callbacks = {}
        self.commands = []
        self.__class__.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def start_notify(self, uuid, callback):
        self.callbacks[uuid] = callback

    async def stop_notify(self, uuid):
        self.callbacks.pop(uuid, None)

    async def write_gatt_char(self, uuid, value, response=True):
        self.commands.append(bytes(value))
        if value == b"1":
            data_uuid = self.config.ch579_data_char_uuid
            frame = _ch579_frame(0x123400, -999)
            self.callbacks[data_uuid](1, bytearray(frame[:11]))
            self.callbacks[data_uuid](1, bytearray(frame[11:]))


class _FailingCh579Client(_Ch579Client):
    async def write_gatt_char(self, uuid, value, response=True):
        self.commands.append(bytes(value))
        if value == b"1":
            raise OSError("device rejected start")


class _SilentCh579Client(_Ch579Client):
    async def write_gatt_char(self, uuid, value, response=True):
        self.commands.append(bytes(value))


class BleGattCaptureTests(unittest.TestCase):
    def setUp(self):
        _Client.instances.clear()
        self.config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            ble_device_profile="esp32_emg",
            ble_service_uuid="service",
            ble_command_rx_uuid="command",
            ble_status_tx_uuid="status",
            ble_notify_char_uuid="data",
            ble_command_timeout_ms=1000,
        )
        _Client.config = self.config

    def test_start_stop_handshake_gates_and_publishes_data(self):
        samples = []
        statuses = []
        capture = BleGattCapture(self.config, _Scanner, _Client)
        self.assertTrue(capture.start(samples.append, statuses.append))
        deadline = time.monotonic() + 2.0
        while len(samples) < 25 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(samples), 25)
        self.assertTrue(capture.is_connected)
        capture.stop()
        self.assertEqual(_Client.instances[0].commands, [b"START_EMG", b"STOP_EMG"])
        self.assertTrue(any("EMG_START_OK" in item for item in statuses))
        self.assertTrue(any("EMG_STOP_OK" in item for item in statuses))

    def test_ch579_profile_uses_commands_1_and_2_and_publishes_emg1_only(self):
        _Ch579Client.instances.clear()
        config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            ble_device_profile="ch579_ads1292",
            ble_address="AA:BB:CC:DD:EE:FF",
            ble_imu_enabled=True,
            ble_gatt_settle_ms=0,
            ch579_emg_shift_bits=8,
        )
        _Ch579Client.config = config
        samples, statuses = [], []
        capture = BleGattCapture(config, _Scanner, _Ch579Client)
        self.assertTrue(capture.start(samples.append, statuses.append))
        deadline = time.monotonic() + 2.0
        while not samples and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].channels, (0x123400,))
        self.assertIsNotNone(samples[0].imu)
        capture.stop()
        self.assertEqual(_Ch579Client.instances[0].commands, [b"1", b"2"])
        self.assertTrue(any("CH579 streaming started" in item for item in statuses))

    def test_ch579_start_reports_real_gatt_command_failure(self):
        config = EmgConfig(
            ble_address="AA:BB:CC:DD:EE:FF",
            ble_command_timeout_ms=1000,
            ble_startup_timeout_ms=2000,
            ble_gatt_settle_ms=0,
        )
        _FailingCh579Client.config = config
        statuses = []
        capture = BleGattCapture(config, _Scanner, _FailingCh579Client)
        self.assertFalse(capture.start(lambda _sample: None, statuses.append))
        self.assertTrue(any("device rejected start" in item for item in statuses))

    def test_ch579_start_requires_a_valid_first_data_frame(self):
        config = EmgConfig(
            ble_address="AA:BB:CC:DD:EE:FF",
            ble_first_data_timeout_ms=100,
            ble_startup_timeout_ms=2000,
            ble_gatt_settle_ms=0,
        )
        _SilentCh579Client.config = config
        statuses = []
        capture = BleGattCapture(config, _Scanner, _SilentCh579Client)
        self.assertFalse(capture.start(lambda _sample: None, statuses.append))
        self.assertTrue(any("no valid data frame" in item for item in statuses))

    def test_saved_address_is_actively_scanned_and_missing_device_is_reported(self):
        _MissingScanner.calls.clear()
        _Ch579Client.instances.clear()
        config = EmgConfig(
            ble_address="AA:BB:CC:DD:EE:01",
            ble_target_scan_seconds=1,
            ble_startup_timeout_ms=2000,
            ble_gatt_settle_ms=0,
        )
        statuses = []
        capture = BleGattCapture(config, _MissingScanner, _Ch579Client)
        self.assertFalse(capture.start(lambda _sample: None, statuses.append))
        self.assertEqual(_MissingScanner.calls, [("AA:BB:CC:DD:EE:01", 1.0)])
        self.assertTrue(any("was not advertising" in item for item in statuses))
        self.assertEqual(_Ch579Client.instances, [])


class EmgManagerTests(unittest.TestCase):
    def test_ch579_bluez_is_the_default_profile(self):
        config = EmgConfig()
        self.assertTrue(config.enabled)
        self.assertEqual(config.capture_backend, "bluez")
        self.assertEqual(config.ble_device_profile, "ch579_ads1292")
        self.assertEqual(config.channel_count, 1)
        self.assertTrue(config.local_feature_fallback)
        self.assertFalse(config.strict_real_mode)
        self.assertEqual(config.plot_window_seconds, 20)
        self.assertEqual(config.plot_max_points, 1200)
        self.assertEqual(config.ui_snapshot_hz, 4.0)
        self.assertEqual(config.worker_cpu, 0)
        self.assertTrue(config.signal_filter_enabled)
        self.assertTrue(config.waveform_show_filtered)
        self.assertEqual(config.noise_threshold, 12.0)
        self.assertEqual(config.active_threshold, 600.0)

    def test_disabled_mode_does_not_start_capture_or_publish_features(self):
        manager = EmgManager(EmgConfig(enabled=False))
        self.assertTrue(manager.start())
        status = manager.runtime_status()
        manager.stop()
        self.assertEqual(status.mode, "disabled")
        self.assertEqual(status.link_state, "disabled")
        self.assertFalse(status.running)
        self.assertIsNone(manager.latest_feature())


class EmgRecorderImuTests(unittest.TestCase):
    def test_optional_imu_is_appended_to_raw_csv_and_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            recorder = EmgRecorder()
            self.assertTrue(recorder.start(temporary))
            recorder.record_raw_sample(
                EmgRawSample(
                    1_000_000_000,
                    7,
                    0,
                    (123,),
                    EmgImuSample((1, 2, 3), (4, 5, 6), b"ABCDEF"),
                )
            )
            recorder.stop()
            with (Path(temporary) / "emg_raw.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                row = next(csv.DictReader(stream))
            summary = json.loads(
                (Path(temporary) / "emg_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(row["ch0"], "123")
            self.assertEqual(row["ch1"], "")
            self.assertEqual(row["gyro_y"], "2")
            self.assertEqual(row["accel_z"], "6")
            self.assertEqual(row["device_trailer_hex"], b"ABCDEF".hex())
            self.assertEqual(summary["imu_rows"], 1)


class _FakeSerialPort:
    def __init__(self, payload):
        self.payload = payload
        self.closed = False

    def read(self, _size):
        if self.payload:
            payload, self.payload = self.payload, b""
            return payload
        time.sleep(0.005)
        return b""

    def cancel_read(self):
        pass

    def close(self):
        self.closed = True


class SerialCaptureTests(unittest.TestCase):
    def test_text_parser_validates_sequence_channels_and_int32_bounds(self):
        sample = SerialEmgCapture.parse_text_line(
            " EMG,4294967295,999999999999,-999999999999 ", 2, 123
        )
        self.assertIsNotNone(sample)
        self.assertEqual(sample.host_ts_ns, 123)
        self.assertEqual(sample.packet_seq, 0xFFFFFFFF)
        self.assertEqual(sample.channels, (2**31 - 1, -(2**31)))
        self.assertIsNone(SerialEmgCapture.parse_text_line("EMG,-1,1,2", 2))
        self.assertIsNone(SerialEmgCapture.parse_text_line("bad", 2))

    def test_serial_worker_accepts_valid_lines_and_counts_invalid_lines(self):
        port = _FakeSerialPort(b"EMG,1,10,-20\r\ninvalid\n")
        capture = SerialEmgCapture(
            EmgConfig(channel_count=2),
            serial_factory=lambda **kwargs: port,
        )
        samples, statuses = [], []
        self.assertTrue(capture.start(samples.append, statuses.append))
        deadline = time.monotonic() + 1.0
        while (not samples or capture.parse_errors == 0) and time.monotonic() < deadline:
            time.sleep(0.01)
        capture.stop()
        self.assertEqual(samples[0].channels, (10, -20))
        self.assertEqual(capture.parse_errors, 1)
        self.assertTrue(port.closed)


class _Rpmsg:
    def __init__(self):
        self.is_connected = False
        self.invalid_feature_packets = 0
        self.chunks = []
        self.on_feature = None

    def set_on_feature(self, callback):
        self.on_feature = callback

    def set_on_status(self, callback):
        self.on_status = callback

    def connect(self):
        self.is_connected = True
        return True

    def close(self):
        self.is_connected = False

    def send_raw_chunk(self, chunk):
        self.chunks.append(chunk)
        channels = tuple(
            EmgChannelFeature(i, rms=100.0 + i, state=EmgMuscleState.SMOOTH_FLEX)
            for i in range(chunk.channel_count)
        )
        self.on_feature(
            EmgFeatureFrame(chunk.host_ts_ns, chunk.seq, chunk.sample_rate_hz, channels)
        )
        return True


class _UnavailableRpmsg:
    is_connected = False
    invalid_feature_packets = 0
    protocol_errors = 0

    def set_on_feature(self, callback):
        self.on_feature = callback

    def set_on_status(self, callback):
        self.on_status = callback

    def connect(self):
        return False

    def close(self):
        pass

    def send_raw_chunk(self, chunk):
        raise AssertionError("RPMsg must not be used during local fallback")


class _FailingSendRpmsg(_Rpmsg):
    def send_raw_chunk(self, chunk):
        self.is_connected = False
        return False


class EmgRealPipelineTests(unittest.TestCase):
    def test_waveform_retains_only_configured_seconds_and_downsamples_peaks(self):
        config = EmgConfig(
            channel_count=1,
            sample_rate_hz=10,
            raw_chunk_samples=1000,
            plot_window_seconds=20,
            plot_max_points=200,
            signal_filter_enabled=False,
            waveform_show_filtered=False,
        )
        manager = EmgManager(config, rpmsg_client=_UnavailableRpmsg())
        for index in range(250):
            manager._handle_raw_sample(
                EmgRawSample(index * 100_000_000, index, 0, (index,))
            )
        waveform, duration = manager.waveform_snapshot()
        self.assertEqual(len(waveform), 1)
        self.assertLessEqual(len(waveform[0]), 200)
        self.assertEqual(min(waveform[0]), 49)
        self.assertEqual(max(waveform[0]), 249)
        self.assertEqual(duration, 20.0)

    def test_repeated_start_does_not_open_a_second_ble_connection(self):
        _Ch579Client.instances.clear()
        config = EmgConfig(
            ble_address="AA:BB:CC:DD:EE:FF",
            raw_chunk_samples=1,
            ble_startup_timeout_ms=2000,
        )
        _Ch579Client.config = config
        manager = EmgManager(
            config,
            BleGattCapture(config, _Scanner, _Ch579Client),
            _UnavailableRpmsg(),
        )
        self.assertTrue(manager.start())
        self.assertTrue(manager.start())
        self.assertEqual(len(_Ch579Client.instances), 1)
        manager.stop()

    def test_runtime_rpmsg_loss_switches_the_same_chunk_to_local_features(self):
        _Ch579Client.instances.clear()
        config = EmgConfig(
            ble_address="AA:BB:CC:DD:EE:FF",
            raw_chunk_samples=1,
            ble_startup_timeout_ms=2000,
        )
        _Ch579Client.config = config
        rpmsg = _FailingSendRpmsg()
        manager = EmgManager(
            config,
            BleGattCapture(config, _Scanner, _Ch579Client),
            rpmsg,
        )
        self.assertTrue(manager.start())
        status = manager.runtime_status()
        feature = manager.latest_feature()
        manager.stop()
        self.assertIsNotNone(feature)
        self.assertEqual(status.feature_backend, "local")
        self.assertGreaterEqual(status.rpmsg_errors, 1)

    def test_ch579_runs_end_to_end_with_local_features_when_rpmsg_is_unavailable(self):
        _Ch579Client.instances.clear()
        config = EmgConfig(
            ble_address="AA:BB:CC:DD:EE:FF",
            raw_chunk_samples=1,
            ble_command_timeout_ms=1000,
            ble_startup_timeout_ms=2000,
        )
        _Ch579Client.config = config
        capture = BleGattCapture(config, _Scanner, _Ch579Client)
        manager = EmgManager(config, capture, _UnavailableRpmsg())
        self.assertTrue(manager.start())
        status = manager.runtime_status()
        feature = manager.latest_feature()
        manager.stop()
        self.assertIsNotNone(feature)
        self.assertEqual(len(feature.channels), 1)
        self.assertEqual(status.feature_backend, "local")
        self.assertFalse(status.rpmsg_connected)
        self.assertEqual(status.link_state, "real-ok")

    def test_ch579_raw_csv_value_is_scaled_only_for_cpu1(self):
        config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            ble_device_profile="ch579_ads1292",
            channel_count=1,
            raw_chunk_samples=1,
            ch579_emg_shift_bits=8,
            signal_filter_enabled=False,
            waveform_show_filtered=False,
        )
        rpmsg = _Rpmsg()
        rpmsg.is_connected = True
        manager = EmgManager(config, rpmsg_client=rpmsg)
        manager._handle_raw_sample(
            EmgRawSample(1_000_000_000, 1, 0, (0x123400,))
        )
        self.assertEqual(len(rpmsg.chunks), 1)
        self.assertEqual(rpmsg.chunks[0].channel_count, 1)
        # CPU1 链使用右移后的 int16
        self.assertEqual(rpmsg.chunks[0].interleaved_samples, (0x1234,))
        # CPU0 波形保留原始位深（24 位有符号），不缩放
        self.assertEqual(manager.recent_waveform(), ((0x123400,),))

    def test_filtered_processing_and_waveform_keep_raw_view_available(self):
        config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            ble_device_profile="ch579_ads1292",
            channel_count=1,
            raw_chunk_samples=1,
            ch579_emg_shift_bits=8,
            signal_filter_enabled=True,
            waveform_show_filtered=True,
        )
        rpmsg = _Rpmsg()
        rpmsg.is_connected = True
        manager = EmgManager(config, rpmsg_client=rpmsg)
        manager._handle_raw_sample(EmgRawSample(1_000_000_000, 1, 0, (250_000,)))
        manager._handle_raw_sample(EmgRawSample(1_002_500_000, 2, 0, (250_000,)))
        self.assertEqual([chunk.interleaved_samples for chunk in rpmsg.chunks], [(0,), (0,)])
        self.assertTrue(manager.waveform_is_filtered())
        self.assertEqual(manager.recent_waveform(), ((0, 0),))
        config.waveform_show_filtered = False
        self.assertFalse(manager.waveform_is_filtered())
        self.assertEqual(manager.recent_waveform(), ((250_000, 250_000),))

    def test_ble_samples_are_chunked_then_cpu1_features_are_published(self):
        config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            ble_device_profile="esp32_emg",
            ble_command_rx_uuid="command",
            ble_status_tx_uuid="status",
            ble_notify_char_uuid="data",
            ble_command_timeout_ms=1000,
            raw_chunk_samples=25,
        )
        _Client.config = config
        capture = BleGattCapture(config, _Scanner, _Client)
        rpmsg = _Rpmsg()
        manager = EmgManager(config, capture, rpmsg)
        self.assertTrue(manager.start())
        deadline = time.monotonic() + 2.0
        while not rpmsg.chunks and time.monotonic() < deadline:
            time.sleep(0.01)
        status = manager.runtime_status()
        manager.stop()
        self.assertEqual(len(rpmsg.chunks), 1)
        self.assertEqual(rpmsg.chunks[0].sample_count, 25)
        self.assertEqual(status.raw_samples, 25)
        self.assertEqual(status.raw_chunks, 1)
        self.assertEqual(status.feature_frames, 1)
        self.assertEqual(status.link_state, "real-ok")


class EmgFeatureAndFusionTests(unittest.TestCase):
    def test_feature_processor_matches_original_threshold_order(self):
        chunk = EmgRawChunk(
            1_000_000_000,
            9,
            1000,
            2,
            (-100, 1, 300, 1, -100, 1, 300, 1),
        )
        frame = EmgFeatureProcessor.process(chunk, 100.0, 10.0)
        self.assertTrue(frame.valid)
        self.assertEqual(frame.channels[0].state, EmgMuscleState.FATIGUE)
        self.assertEqual(frame.channels[1].state, EmgMuscleState.REST)
        self.assertAlmostEqual(frame.channels[0].rms, (50_000.0) ** 0.5)
        self.assertAlmostEqual(frame.channels[0].fatigue_index, 2.0 / 3.0)

    def test_fusion_buffer_nearest_pruning_and_interval_summary(self):
        buffer = EmgFusionBuffer(keep_ns=100)

        def feature(timestamp, seq, state, rms):
            return EmgFeatureFrame(
                timestamp,
                seq,
                1000,
                (EmgChannelFeature(0, rms=rms, fatigue_index=0.5, state=state),),
            )

        buffer.push_feature(feature(100, 1, EmgMuscleState.REST, 5.0))
        buffer.push_feature(feature(150, 2, EmgMuscleState.TREMOR, 20.0))
        buffer.push_feature(feature(250, 3, EmgMuscleState.FATIGUE, 30.0))
        self.assertEqual(buffer.nearest(160, 20).seq, 2)
        self.assertIsNone(buffer.nearest(100, 10))
        summary = buffer.summary_for_interval(140, 260)
        self.assertEqual(summary.frame_count, 2)
        self.assertEqual(summary.channel_observations, 2)
        self.assertAlmostEqual(summary.active_ratio, 1.0)
        self.assertAlmostEqual(summary.tremor_ratio, 0.5)
        self.assertAlmostEqual(summary.fatigue_ratio, 0.5)
        self.assertEqual(summary.dominant_state, EmgMuscleState.TREMOR)

    def test_manager_device_selection_and_scanner_contract(self):
        class Scanner:
            def scan(self, seconds):
                return EmgBluetoothScanResult(
                    True,
                    "scan finished",
                    (EmgBluetoothDevice("AA:BB", "EMG", -42),),
                )

        config = EmgConfig()
        manager = EmgManager(config, bluetooth_scanner=Scanner())
        self.assertEqual(manager.scan_devices(1).devices[0].name, "EMG")
        self.assertTrue(manager.connect_ble("AA:BB"))
        self.assertEqual(config.ble_address, "AA:BB")
        self.assertTrue(manager.connect_ble("/dev/rfcomm2"))
        self.assertEqual(config.serial_device, "/dev/rfcomm2")

    def test_serial_samples_use_same_raw_chunk_and_cpu1_feature_path(self):
        lines = b"".join(f"EMG,{index},{index},{-index}\n".encode() for index in range(25))
        port = _FakeSerialPort(lines)
        config = EmgConfig(
            enabled=True,
            capture_backend="serial",
            raw_chunk_samples=25,
        )
        serial_capture = SerialEmgCapture(
            config, serial_factory=lambda **kwargs: port
        )
        rpmsg = _Rpmsg()
        manager = EmgManager(config, rpmsg_client=rpmsg, serial_capture=serial_capture)
        self.assertTrue(manager.start())
        deadline = time.monotonic() + 2.0
        while not rpmsg.chunks and time.monotonic() < deadline:
            time.sleep(0.01)
        status = manager.runtime_status()
        manager.stop()
        self.assertEqual(len(rpmsg.chunks), 1)
        self.assertEqual(status.raw_samples, 25)
        self.assertEqual(status.feature_frames, 1)
        self.assertEqual(status.link_state, "real-ok")


class MultiEmgManagerTests(unittest.TestCase):
    class Child:
        def __init__(self, config):
            self.config = config
            self.status_callback = None
            self.feature_callback = None
            self.status = EmgRuntimeStatus(
                enabled=True,
                mode="real",
                capture_backend="bluez",
                device_profile="ch579_ads1292",
                feature_backend="local",
                message="ready",
            )
            suffix = int(str(config.ble_address).split(":")[-1], 16)
            self.value = suffix

        def set_on_status(self, callback):
            self.status_callback = callback

        def set_on_feature(self, callback):
            self.feature_callback = callback

        def start(self):
            self.status.running = True
            self.status.ble_connected = True
            self.status.link_state = "real-ok"
            self.status.estimated_sample_rate_hz = 1000.0 + self.value
            self.status.message = "streaming started"
            if self.status_callback:
                self.status_callback(self.status)
            return True

        def stop(self):
            self.status.running = False
            self.status.ble_connected = False

        def runtime_status(self):
            return self.status

        def latest_feature(self):
            return EmgFeatureFrame(
                1_000_000_000 + self.value,
                self.value,
                1000 + self.value,
                (EmgChannelFeature(
                    0, rms=float(self.value),
                    state=EmgMuscleState.SMOOTH_FLEX,
                ),),
            )

        def nearest_feature(self, *_args):
            return self.latest_feature()

        def waveform_snapshot(self, _max_samples=None):
            return ((self.value, self.value + 1),), 0.002

        def start_recording(self, _directory):
            self.status.recording = True
            return True

        def stop_recording(self):
            self.status.recording = False

        def summary_for_interval(self, _start, _end):
            return SimpleNamespace(
                frame_count=1,
                channel_observations=1,
                active_ratio=1.0,
                fatigue_ratio=0.0,
                tremor_ratio=0.0,
                avg_rms=float(self.value),
                max_rms=float(self.value),
                avg_fatigue_index=0.0,
                dominant_state=EmgMuscleState.SMOOTH_FLEX,
            )

    def test_two_devices_are_aggregated_as_named_body_part_channels(self):
        config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            ble_device_profile="ch579_ads1292",
            device_count=2,
            ble_multi_connect_delay_ms=0,
            devices=[
                EmgDeviceConfig("emg_1", "左前臂", "AA:BB:CC:DD:01"),
                EmgDeviceConfig("emg_2", "右小腿", "AA:BB:CC:DD:02"),
            ],
        )
        manager = MultiEmgManager(config, manager_factory=self.Child)
        self.assertTrue(manager.start())
        status = manager.runtime_status()
        self.assertEqual(status.configured_devices, 2)
        self.assertEqual(status.connected_devices, 2)
        self.assertTrue(status.ble_connected)
        self.assertEqual(status.feature_backend, "local-multi")
        waveform, duration = manager.waveform_snapshot()
        self.assertEqual(waveform, ((1, 2), (2, 3)))
        self.assertEqual(duration, 0.002)
        labels, rates, durations, connected = manager.waveform_metadata()
        self.assertEqual(labels, ("左前臂", "右小腿"))
        self.assertEqual(rates, (1001, 1002))
        self.assertEqual(durations, (0.002, 0.002))
        self.assertEqual(connected, (True, True))
        feature = manager.latest_feature()
        self.assertEqual([item.channel for item in feature.channels], [0, 1])
        self.assertEqual([item.rms for item in feature.channels], [1.0, 2.0])
        manager.stop()

    def test_duplicate_addresses_are_rejected_before_connecting(self):
        config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            device_count=2,
            ble_multi_connect_delay_ms=0,
            devices=[
                EmgDeviceConfig("emg_1", "左臂", "AA:BB:CC:DD:01"),
                EmgDeviceConfig("emg_2", "右臂", "AA:BB:CC:DD:01"),
            ],
        )
        manager = MultiEmgManager(config, manager_factory=self.Child)
        self.assertFalse(manager.start())
        self.assertEqual(manager.runtime_status().connected_devices, 0)


class EmgSampleRateEstimationTests(unittest.TestCase):
    def test_count_samples_estimates_rate_after_one_second_window(self):
        now = [1_000_000_000]
        clock = lambda: now[0]
        capture = BleGattCapture(EmgConfig(enabled=True), clock_ns=clock)
        # 前 1 秒窗口未满，估算值仍为 0
        capture._count_samples(25)
        self.assertEqual(capture.estimated_sample_rate_hz, 0.0)
        # 推进到恰好 1 秒：25 样本 / 1 秒 = 25 Hz
        now[0] += 1_000_000_000
        capture._count_samples(0)  # decoded<=0 不触发累计
        self.assertEqual(capture.estimated_sample_rate_hz, 0.0)
        now[0] += 1
        capture._count_samples(0)
        self.assertEqual(capture.estimated_sample_rate_hz, 0.0)
        # 再推进一个完整窗口：另一批样本后应算出实际速率
        now[0] += 999_999_999
        capture._count_samples(25)
        self.assertAlmostEqual(capture.estimated_sample_rate_hz, 25.0, places=1)

    def test_sample_rate_falls_back_to_config_before_estimate(self):
        clock = lambda: time.monotonic_ns()
        capture = BleGattCapture(EmgConfig(enabled=True, sample_rate_hz=1000), clock_ns=clock)
        # 未估算时退回配置
        self.assertEqual(capture._sample_rate_hz(), 1000)
        # 手动设置估算后优先使用估算
        capture.estimated_sample_rate_hz = 1200.0
        self.assertEqual(capture._sample_rate_hz(), 1200)

    def test_chunk_uses_effective_rate_falling_back_to_config(self):
        rpmsg = _Rpmsg()
        rpmsg.is_connected = True
        config = EmgConfig(
            enabled=True,
            capture_backend="bluez",
            ble_device_profile="esp32_emg",
            channel_count=2,
            raw_chunk_samples=2,
            sample_rate_hz=1000,
        )
        manager = EmgManager(config, rpmsg_client=rpmsg)
        # 无估算时组块采样率回退配置
        manager._handle_raw_sample(EmgRawSample(1_000_000_000, 1, 0, (1, 2)))
        manager._handle_raw_sample(EmgRawSample(1_000_000_001, 2, 1, (3, 4)))
        self.assertEqual(len(rpmsg.chunks), 1)
        self.assertEqual(rpmsg.chunks[0].sample_rate_hz, 1000)
        # 给出 BLE 估算后，组块采用估算值
        manager._ble.estimated_sample_rate_hz = 4831.0
        manager._handle_raw_sample(EmgRawSample(1_000_000_002, 3, 2, (5, 6)))
        manager._handle_raw_sample(EmgRawSample(1_000_000_003, 4, 3, (7, 8)))
        self.assertEqual(len(rpmsg.chunks), 2)
        self.assertEqual(rpmsg.chunks[1].sample_rate_hz, 4831)


if __name__ == "__main__":
    unittest.main(verbosity=2)
