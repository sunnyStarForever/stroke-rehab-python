import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("STROKE_VOICE_ENABLED", "false")
if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from rehab_engine._stub import PipelineConfig
from rehab_engine.preview import PreviewFrame
from ui.pages.training_page import TrainingPage, TrainingState
from ui.widgets.emg_panel import EmgFeatureWaveform


APP = QApplication.instance() or QApplication(sys.argv)


class _FakePipeline:
    def __init__(self, session_dir: str):
        self.is_running = False
        self.is_stopping = False
        self.is_recording = False
        self.start_calls = 0
        self.emg_debug_start_calls = 0
        self.emg_debug_stop_calls = 0
        self.is_emg_debug_active = False
        self.record_calls = 0
        self.session_dir = session_dir
        self.camera_status = {"error": ""}
        self.preview = mock.Mock()
        self.preview.latest_frame.return_value = None

    def start(self):
        self.start_calls += 1
        self.is_running = True
        return True

    @property
    def emg_status(self):
        return mock.Mock(message="EMG real bluez pipeline started")

    def start_emg_debug(self):
        self.emg_debug_start_calls += 1
        self.is_emg_debug_active = True
        return True

    def stop_emg_debug(self, on_complete=None):
        self.emg_debug_stop_calls += 1
        self.is_emg_debug_active = False
        if on_complete:
            on_complete(True, "EMG stopped")

    def emg_preview_frame(self):
        return PreviewFrame(
            emg_status=(
                "mode=real profile=ch579_ads1292 features=local "
                + ("ble=connected EMG running" if self.is_emg_debug_active
                   else "ble=off EMG stopped")),
            emg_sample_rate_hz=1000,
            emg_rms=[120.0] if self.is_emg_debug_active else [],
            emg_waveform=[[-30, -10, 20, 40]] if self.is_emg_debug_active else [],
            emg_plot_window_seconds=20.0,
            emg_waveform_duration_seconds=0.004,
        )

    def start_recording(self, _root):
        self.record_calls += 1
        self.is_recording = True
        Path(self.session_dir).mkdir(parents=True, exist_ok=True)
        return self.session_dir

    def stop(self, on_complete=None):
        self.is_running = False
        self.is_recording = False
        if on_complete:
            on_complete(True, "stopped")

    def performance_stats(self):
        return {"worker_fps": 20.0}


class StagedTrainingStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = PipelineConfig()
        config.voice.enabled = False
        config.emg.ble_address = "AA:BB:CC:DD:EE:FF"
        self.page = TrainingPage(config)
        self.page._preview_timer.stop()
        self.fake = _FakePipeline(str(Path(self.tmp.name) / "session"))
        self.page._pipeline = self.fake
        self.page._capture_preflight_checks = lambda: ([], [])
        self.page._training_preflight_checks = lambda: []
        self.page._ensure_score_service = mock.Mock(return_value=True)

    def tearDown(self):
        self.page._preview_timer.stop()
        self.page._training_timer.stop()
        self.page._voice.stop()
        self.page.deleteLater()
        APP.processEvents()
        self.tmp.cleanup()

    def _wait_for(self, predicate, timeout=2.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            APP.processEvents()
            time.sleep(0.01)
        self.assertTrue(predicate())

    def test_capture_precedes_training_and_pipeline_starts_once(self):
        self.assertEqual(self.page._state, TrainingState.IDLE)
        self.assertTrue(self.page._btn_capture.isEnabled())
        self.assertFalse(self.page._btn_start.isEnabled())

        self.page._on_start_capture()
        self._wait_for(lambda: self.page._state == TrainingState.CAPTURING)
        self.assertEqual(self.fake.start_calls, 1)
        self.assertEqual(self.fake.record_calls, 0)
        self.assertFalse(self.page._session_dir)
        self.assertTrue(self.page._btn_start.isEnabled())
        self.assertGreaterEqual(self.page._ensure_score_service.call_count, 1)
        self.assertTrue(all(
            call.kwargs.get("prewarm")
            for call in self.page._ensure_score_service.call_args_list
        ))

        with mock.patch.object(self.page._course_runner, "start_course", return_value=True):
            self.page._on_start()
        self.assertEqual(self.fake.start_calls, 1)
        self.assertEqual(self.fake.record_calls, 1)
        self.assertEqual(self.page._state, TrainingState.TRAINING)

    def test_running_score_service_is_reused_for_action_switch(self):
        class RunningBridge:
            is_running = True
            is_starting = False
            requested_action_id = "M7"

            def __init__(self):
                self.actions = []
                self.stopped = False

            def set_action(self, action_id, fps):
                self.actions.append((action_id, fps))
                return True

            def stop(self):
                self.stopped = True

        bridge = RunningBridge()
        self.fake.is_running = True
        self.page._score_bridge = bridge
        action = self.page._current_course.actions[0]
        ok = TrainingPage._ensure_score_service(self.page, action, 18.0)
        self.assertTrue(ok)
        self.assertEqual(bridge.actions, [(action.action_id, 18.0)])
        self.assertFalse(bridge.stopped)

    def test_emg_debug_connects_without_starting_camera_pipeline(self):
        self.page._on_toggle_emg_debug()
        self._wait_for(lambda: self.page._emg_debug_state == "running")
        self.assertEqual(self.fake.emg_debug_start_calls, 1)
        self.assertEqual(self.fake.start_calls, 0)
        self.assertFalse(self.page._btn_capture.isEnabled())
        self.assertEqual(self.page._btn_emg_debug.text(), "停止肌电调试")

        self.page._refresh_preview()
        self.assertEqual(self.page._emg_panel._status_dot.text(), "已连接")
        self.assertEqual(
            self.page._emg_panel._waveform._samples[0], [-30.0, -10.0, 20.0, 40.0])
        self.assertIn("/20 秒", self.page._emg_panel._waveform_hint.text())

        self.page._on_toggle_emg_debug()
        self._wait_for(lambda: self.page._emg_debug_state == "stopped")
        self.assertEqual(self.fake.emg_debug_stop_calls, 1)
        self.assertTrue(self.page._btn_capture.isEnabled())

    def test_feature_plot_prunes_values_older_than_configured_window(self):
        plot = EmgFeatureWaveform("EMG1")
        plot.add_values({"rms": 1.0}, timestamp_ns=1_000_000_000,
                        window_seconds=20)
        plot.add_values({"rms": 2.0}, timestamp_ns=10_000_000_000,
                        window_seconds=20)
        plot.add_values({"rms": 3.0}, timestamp_ns=22_000_000_000,
                        window_seconds=20)
        self.assertEqual(
            [value for _timestamp, value in plot._history["rms"]],
            [2.0, 3.0],
        )
        plot.deleteLater()

    def test_emg_panel_displays_multiple_named_body_parts(self):
        frame = PreviewFrame(
            emg_status=(
                "mode=real profile=ch579_ads1292 features=local-multi "
                "rpmsg=off ble=connected devices=3/3 3/3 台肌电设备已连接"
            ),
            emg_sample_rate_hz=1000,
            emg_rms=[100.0, 200.0, 300.0],
            emg_fatigue_index=[0.1, 0.2, 0.3],
            emg_waveform=[[1, 2], [3, 4], [5, 6]],
            emg_channel_labels=["左前臂", "右前臂", "左小腿"],
            emg_channel_connected=[True, True, True],
            emg_waveform_filtered=True,
            emg_sample_rates_hz=[401, 194, 380],
            emg_waveform_durations_seconds=[20.0, 19.8, 20.0],
            emg_plot_window_seconds=20.0,
            emg_waveform_duration_seconds=0.002,
        )
        self.page._emg_panel.set_frame(frame)
        self.assertEqual(len(self.page._emg_panel._waveform._samples), 3)
        self.assertEqual(
            self.page._emg_panel._waveform._labels,
            ["左前臂", "右前臂", "左小腿"],
        )
        self.assertEqual(
            [row[0].text() for row in self.page._emg_panel._ch_bars[:3]],
            ["左前臂", "右前臂", "左小腿"],
        )
        self.assertEqual(self.page._emg_panel._status_dot.text(), "已连接")
        self.assertIn("实时滤波后肌电波形", self.page._emg_panel._waveform_hint.text())
        self.page.resize(1280, 800)
        self.page.show()
        APP.processEvents()
        self.assertFalse(self.page._emg_panel._waveform.isVisible())
        self.assertFalse(self.page._emg_panel._waveform_hint.isVisible())

        self.page._emg_panel._open_waveform_dialog()
        APP.processEvents()
        dialog = self.page._emg_panel._waveform_dialog
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog._waveform._labels, ["左前臂", "右前臂", "左小腿"])
        self.assertEqual(dialog._waveform._rates, [401, 194, 380])
        self.assertEqual(dialog.windowTitle(), "滤波后肌电实时波形")
        dialog_image = dialog.grab()
        self.assertFalse(dialog_image.isNull())
        self.assertEqual(len(dialog._waveform._label_rects), 3)
        for label_rect, plot_rect in zip(
            dialog._waveform._label_rects,
            dialog._waveform._plot_rects,
        ):
            self.assertLessEqual(label_rect.right(), plot_rect.left())
        dialog.close()
        self.page.hide()

    def test_capture_frames_do_not_reach_scoring_or_csv(self):
        self.page._update_state(TrainingState.CAPTURING)
        bridge = mock.Mock()
        recorder = mock.Mock()
        self.page._score_bridge = bridge
        self.page._scoring_recorder = recorder
        self.page._on_pipeline_frame(mock.Mock())
        bridge.submit_skeleton.assert_not_called()
        recorder.append.assert_not_called()

    def test_failed_or_stale_capture_start_never_enables_training(self):
        self.page._start_generation = 4
        self.page._update_state(TrainingState.STARTING_CAPTURE)
        self.page._on_pipeline_started(3, True, "")
        self.assertFalse(self.fake.is_running)
        self.assertEqual(self.page._state, TrainingState.STARTING_CAPTURE)

        self.page._on_pipeline_started(4, False, "camera unavailable")
        self.assertEqual(self.page._state, TrainingState.IDLE)
        self.assertFalse(self.page._btn_start.isEnabled())

    def test_button_matrix_covers_capture_training_pause_finish_and_restart(self):
        self.fake.is_running = True
        cases = (
            (TrainingState.STARTING_CAPTURE, (False, False, False, False)),
            (TrainingState.CAPTURING, (False, True, False, True)),
            (TrainingState.TRAINING, (False, False, True, True)),
            (TrainingState.RESTING, (False, False, True, True)),
            (TrainingState.PAUSED, (False, False, True, True)),
            (TrainingState.STOPPING, (False, False, False, False)),
            (TrainingState.FINISHED, (True, False, False, False)),
        )
        for state, expected in cases:
            self.page._update_state(state)
            actual = (
                self.page._btn_capture.isEnabled(),
                self.page._btn_start.isEnabled(),
                self.page._btn_pause.isEnabled(),
                self.page._btn_stop.isEnabled(),
            )
            self.assertEqual(actual, expected, state.name)

    def test_unexpected_capture_stop_restores_idle_without_session(self):
        self.fake.is_running = False
        self.page._update_state(TrainingState.CAPTURING)
        self.page._refresh_preview()
        self.assertEqual(self.page._state, TrainingState.IDLE)
        self.assertFalse(self.page._session_dir)


if __name__ == "__main__":
    unittest.main(verbosity=2)
