import struct
import sys
import csv
import json
import tempfile
import time
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

from rehab_engine import EmgConfig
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
    EmgImuSample,
    EmgMuscleState,
    EmgRawSample,
    EmgRawChunk,
    EmgRpmsgClient,
    EmgRpmsgProtocol,
    SerialEmgCapture,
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


class EmgRpmsgProtocolTests(unittest.TestCase):
    def test_config_and_raw_chunk_match_cpu1_v1_contract(self):
        config = EmgConfig(raw_chunk_samples=25, channel_count=2)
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


class _Scanner:
    @staticmethod
    async def discover(timeout=4.0):
        return [_Device()]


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
        )
        _SilentCh579Client.config = config
        statuses = []
        capture = BleGattCapture(config, _Scanner, _SilentCh579Client)
        self.assertFalse(capture.start(lambda _sample: None, statuses.append))
        self.assertTrue(any("no valid data frame" in item for item in statuses))


class EmgManagerTests(unittest.TestCase):
    def test_ch579_bluez_is_the_default_profile(self):
        config = EmgConfig()
        self.assertTrue(config.enabled)
        self.assertEqual(config.capture_backend, "bluez")
        self.assertEqual(config.ble_device_profile, "ch579_ads1292")
        self.assertEqual(config.channel_count, 1)
        self.assertTrue(config.local_feature_fallback)
        self.assertFalse(config.strict_real_mode)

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
        )
        rpmsg = _Rpmsg()
        rpmsg.is_connected = True
        manager = EmgManager(config, rpmsg_client=rpmsg)
        manager._handle_raw_sample(
            EmgRawSample(1_000_000_000, 1, 0, (0x123400,))
        )
        self.assertEqual(len(rpmsg.chunks), 1)
        self.assertEqual(rpmsg.chunks[0].channel_count, 1)
        self.assertEqual(rpmsg.chunks[0].interleaved_samples, (0x1234,))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
