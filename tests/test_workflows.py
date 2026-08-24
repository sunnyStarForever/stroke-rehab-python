"""Integration checks for the training workflow added around the UI."""

import json
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from rehab_engine._stub import EmgDeviceConfig, PipelineConfig
from rehab_engine.config_loader import _load_yaml, load_pipeline_config, save_pipeline_config
from rehab_engine.course import Course, CourseAction, CourseRepository, CourseRunner, RunnerState
from rehab_engine.reporting import analyze_skeleton_csv, generate_session_report
from rehab_engine.inference import BoundingBox2D, Keypoint2D, PoseInferenceResult
from rehab_engine.scoring import ScoreResult
from rehab_engine.sensor_pipeline import RecordingOptions, SensorPipeline
from rehab_engine.emg import (
    EmgChannelFeature,
    EmgFeatureFrame,
    EmgMuscleState,
    EmgRuntimeStatus,
)


class CourseRunnerWorkflowTests(unittest.TestCase):
    def test_stop_cancels_pending_rest_timer_without_advancing(self):
        runner = CourseRunner()
        course = Course(
            course_id="stop-race",
            actions=[
                CourseAction(action_id="M1", target_reps=1, rest_sec_after=1),
                CourseAction(action_id="M2", target_reps=1),
            ],
        )
        runner.start_course(course)
        runner.on_score_updated(ScoreResult(count=1, completed_count=1, overall_score=80))
        runner.stop_course()
        time.sleep(1.2)
        self.assertEqual(runner.state, RunnerState.IDLE)
        self.assertEqual(runner.current_action_index, -1)


class PipelineConfigWorkflowTests(unittest.TestCase):
    def test_legacy_two_frame_user_queue_cannot_override_six_frame_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            user_config = Path(tmp) / "config.user.json"
            user_config.write_text(
                json.dumps({"pose": {"pose_interval": 6, "max_pair_queue": 2}}),
                encoding="utf-8",
            )
            project_root = Path(__file__).resolve().parent.parent
            with mock.patch.dict(
                "os.environ", {"STROKE_USER_CONFIG": str(user_config)}
            ):
                config = load_pipeline_config(project_root)
        self.assertEqual(config.pose.pose_interval, 6)
        self.assertEqual(config.pose.max_pair_queue, 8)

    def test_pause_and_resume_preserve_rest_countdown(self):
        runner = CourseRunner()
        course = Course(
            course_id="test",
            course_name="test",
            actions=[
                CourseAction(action_id="M1", name_cn="A", target_reps=1, rest_sec_after=2),
                CourseAction(action_id="M2", name_cn="B", target_reps=1),
            ],
        )
        self.assertTrue(runner.start_course(course))
        runner.on_score_updated(ScoreResult(count=1, completed_count=1, overall_score=80))
        self.assertEqual(runner.state, RunnerState.RESTING)
        self.assertTrue(runner.pause_course())
        remaining = runner.rest_remaining_sec
        time.sleep(1.1)
        self.assertEqual(runner.state, RunnerState.PAUSED)
        self.assertEqual(runner.rest_remaining_sec, remaining)
        self.assertTrue(runner.resume_course())
        deadline = time.monotonic() + 2.5
        while runner.current_action_index != 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(runner.current_action_index, 1)
        self.assertEqual(runner.state, RunnerState.TRAINING)
        runner.stop_course()


class PipelineWorkflowTests(unittest.TestCase):
    def test_emg_debug_runs_and_builds_preview_without_starting_camera(self):
        class FakeEmgManager:
            def __init__(self):
                self.started = 0
                self.stopped = 0
                self.status = EmgRuntimeStatus(
                    enabled=True,
                    running=False,
                    mode="real",
                    capture_backend="bluez",
                    device_profile="ch579_ads1292",
                    feature_backend="local",
                    message="ready",
                )
                self.feature = EmgFeatureFrame(
                    host_ts_ns=time.monotonic_ns(),
                    seq=3,
                    sample_rate_hz=1000,
                    channels=(EmgChannelFeature(
                        0, rms=123.0, fatigue_index=0.25,
                        state=EmgMuscleState.SMOOTH_FLEX),),
                )

            def start(self):
                self.started += 1
                self.status.running = True
                self.status.ble_connected = True
                self.status.message = "EMG real bluez pipeline started"
                return True

            def stop(self):
                self.stopped += 1
                self.status.running = False
                self.status.ble_connected = False
                self.status.message = "EMG stopped"

            def runtime_status(self):
                return self.status

            def latest_feature(self):
                return self.feature

            def nearest_feature(self, *_args):
                return self.feature

            def recent_waveform(self, _max_samples=600):
                return ((-20, -5, 10, 30),)

            def waveform_snapshot(self, _max_samples=None):
                return self.recent_waveform(), 0.004

        config = PipelineConfig()
        config.emg.enabled = True
        pipeline = SensorPipeline(config)
        fake = FakeEmgManager()
        pipeline._emg = fake

        self.assertTrue(pipeline.start_emg_debug())
        self.assertTrue(pipeline.is_emg_debug_active)
        self.assertFalse(pipeline.is_running)
        self.assertEqual(fake.started, 1)
        frame = pipeline.emg_preview_frame()
        self.assertIn("ble=connected", frame.emg_status)
        self.assertEqual(frame.emg_rms, [123.0])
        self.assertEqual(frame.emg_fatigue_index, [0.25])
        self.assertEqual(frame.emg_waveform, [[-20, -5, 10, 30]])
        self.assertEqual(frame.emg_plot_window_seconds, 20.0)
        self.assertEqual(frame.emg_waveform_duration_seconds, 0.004)

        stopped = threading.Event()
        pipeline.stop_emg_debug(lambda ok, _message: stopped.set() if ok else None)
        self.assertTrue(stopped.wait(3.0))
        self.assertFalse(pipeline.is_emg_debug_active)
        self.assertEqual(fake.stopped, 1)

    def test_worker_reuses_bgr_and_converts_preview_once(self):
        config = PipelineConfig()
        pipeline = SensorPipeline(config)
        pipeline._stub_mode = False
        pipeline._pose_models_ready = False
        pipeline._align_depth = lambda image, _unit: image
        delivered = threading.Event()
        pipeline.set_on_frame(lambda _frame: delivered.set())
        bgr = np.zeros((8, 10, 3), dtype=np.uint8)
        depth = np.ones((8, 10), dtype=np.uint16)
        pair = {
            "ts": 100, "mock": False, "bgr_image": bgr,
            "depth_image": depth, "width": 10, "height": 8,
            "depth_width": 10, "depth_height": 8,
        }
        conversions = []
        original = cv2.cvtColor

        def counted(image, code, *args, **kwargs):
            if code == cv2.COLOR_BGR2RGB:
                conversions.append(code)
            return original(image, code, *args, **kwargs)

        pipeline._running.set()
        worker = threading.Thread(target=pipeline._worker_loop, daemon=True)
        with mock.patch("cv2.cvtColor", side_effect=counted):
            worker.start()
            pipeline._enqueue_pair(pair)
            self.assertTrue(delivered.wait(2.0))
            pipeline._running.clear()
            worker.join(1.0)
        self.assertEqual(len(conversions), 1)

    def test_pair_queue_discards_oldest_and_pose_runs_on_first_frame(self):
        config = PipelineConfig()
        config.pose.max_pair_queue = 2
        pipeline = SensorPipeline(config)
        pipeline._enqueue_pair({"id": 1})
        pipeline._enqueue_pair({"id": 2})
        pipeline._enqueue_pair({"id": 3})
        self.assertEqual(pipeline._pair_queue.get_nowait()["id"], 2)
        self.assertEqual(pipeline._pair_queue.get_nowait()["id"], 3)
        self.assertEqual(pipeline.performance_stats()["dropped_pairs"], 1)

        class Estimator:
            def __init__(self):
                self.calls = 0

            def infer(self, _image, box):
                self.calls += 1
                points = [Keypoint2D(100 + i, 100 + i, 0.9, 0.9, True) for i in range(26)]
                return PoseInferenceResult(points, box, True, 26, 0.9, 0.0, 1.0)

        estimator = Estimator()
        pipeline._pose_models_ready = True
        pipeline._python_inference = True
        pipeline._pose_estimator = estimator
        bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        pipeline._infer_pose_full(bgr, None, 6)
        self.assertEqual(estimator.calls, 1)
        pipeline._infer_pose_full(bgr, None, 6)
        self.assertEqual(estimator.calls, 1)
        config.pose.enable_pose_reuse = False
        pipeline._infer_pose_full(bgr, None, 6)
        self.assertEqual(estimator.calls, 2)

    def test_async_pose_inference_does_not_block_depth_frame_reuse(self):
        config = PipelineConfig()
        config.pose.enable_cpu_affinity = False
        config.pose.pose_interval = 6
        pipeline = SensorPipeline(config)

        started = threading.Event()
        release = threading.Event()

        class SlowEstimator:
            def infer(self, _image, box):
                started.set()
                release.wait(2.0)
                points = [
                    Keypoint2D(100 + i, 100 + i, 0.9, 0.9, True)
                    for i in range(26)
                ]
                return PoseInferenceResult(points, box, True, 26, 0.9, 0.0, 250.0)

        pipeline._pose_models_ready = True
        pipeline._python_inference = True
        pipeline._pose_estimator = SlowEstimator()
        pipeline._running.set()
        pose_worker = threading.Thread(
            target=pipeline._pose_inference_loop, daemon=True)
        pose_worker.start()
        bgr = np.zeros((240, 320, 3), dtype=np.uint8)

        before = time.monotonic()
        pipeline._infer_pose_async(bgr, None, 6)
        self.assertTrue(started.wait(1.0))
        for _ in range(12):
            pipeline._infer_pose_async(bgr, None, 6)
        self.assertLess(time.monotonic() - before, 0.2)

        release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not pipeline._last_j2d:
            pipeline._infer_pose_async(bgr, None, 6)
            time.sleep(0.01)
        pipeline._running.clear()
        pose_worker.join(1.0)
        self.assertEqual(len(pipeline._last_j2d), 22)

    def test_record_pairs_debug_rejects_untrusted_stub_depth(self):
        config = PipelineConfig()
        config.record_pairs = True
        config.device.rgb_width = 64
        config.device.rgb_height = 48
        config.device.depth_width = 64
        config.device.depth_height = 48
        with tempfile.TemporaryDirectory() as tmp:
            config.record_path = tmp
            pipeline = SensorPipeline(config)
            self.assertTrue(pipeline.start())
            time.sleep(0.12)
            stopped = threading.Event()
            pipeline.stop(lambda *_: stopped.set())
            self.assertTrue(stopped.wait(3.0))
            sessions = [path for path in Path(tmp).iterdir() if path.is_dir()]
            self.assertEqual(len(sessions), 1)
            rows = (sessions[0] / "pairs.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 1)
            self.assertFalse(list(sessions[0].glob("pair_*_rgb.png")))
            self.assertFalse(list(sessions[0].glob("pair_*_depth_raw_u16.png")))
            self.assertFalse(list(sessions[0].glob("pair_*_depth_aligned_u16.png")))

    def test_async_stop_returns_immediately_and_waits_for_cleanup(self):
        pipeline = SensorPipeline(PipelineConfig())
        completed = threading.Event()
        result = []
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(pipeline.start())
            pipeline.start_recording(tmp)
            time.sleep(0.15)
            started = time.monotonic()
            pipeline.stop(lambda ok, message: (result.append((ok, message)), completed.set()))
            self.assertLess(time.monotonic() - started, 0.1)
            self.assertTrue(completed.wait(3.0))
            self.assertTrue(result[0][0], result[0][1])
            self.assertFalse(pipeline.is_running)
            self.assertFalse(pipeline.is_recording)
            self.assertFalse(pipeline.is_stopping)
            self.assertTrue(pipeline.start())
            restarted = threading.Event()
            pipeline.stop(lambda *_: restarted.set())
            self.assertTrue(restarted.wait(3.0))

    def test_recording_pause_skips_frames_and_resume_continues(self):
        config = PipelineConfig()
        config.device.rgb_fps = 30
        pipeline = SensorPipeline(config)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(pipeline.start())
            session = pipeline.start_recording(
                RecordingOptions(tmp, True, True, False))
            time.sleep(0.25)
            self.assertTrue(pipeline.pause_recording())
            time.sleep(0.10)
            paused_frames = pipeline.recording_stats()["rgb_frames"]
            time.sleep(0.20)
            self.assertEqual(pipeline.recording_stats()["rgb_frames"], paused_frames)
            self.assertTrue(pipeline.resume_recording())
            time.sleep(0.20)
            self.assertGreater(pipeline.recording_stats()["rgb_frames"], paused_frames)
            self.assertEqual(pipeline.recording_stats()["frames"], 0)
            self.assertEqual(pipeline.recording_stats()["depth_frames"], 0)
            pipeline.stop_recording()
            pipeline.stop()
            self.assertTrue((Path(session) / "skeleton_3d.csv").exists())
            self.assertGreater((Path(session) / "rgb.mp4").stat().st_size, 0)
            meta = json.loads((Path(session) / "meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["record_rgb"])
            self.assertFalse(meta["record_depth"])
            self.assertGreater(meta["saved_rgb_frames"], 0)
            self.assertEqual(Path(session).parent.parent.name, "output")

    def test_default_recording_skips_mp4_encoder_but_keeps_session_data(self):
        pipeline = SensorPipeline(PipelineConfig())
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(pipeline.start())
            session = Path(pipeline.start_recording(tmp))
            time.sleep(0.20)
            stats = pipeline.recording_stats()
            pipeline.stop_recording()
            pipeline.stop()
            self.assertFalse((session / "rgb.mp4").exists())
            self.assertFalse((session / "depth.avi").exists())
            self.assertEqual(stats["rgb_path"], "")
            self.assertEqual(stats["depth_path"], "")
            self.assertEqual(stats["received"], 0)
            self.assertTrue((session / "skeleton_3d.csv").exists())
            meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["record_rgb"])
            self.assertFalse(meta["record_depth"])
            self.assertIsNone(meta["rgb_video"])

    def test_optional_depth_video_rejects_untrusted_stub_depth(self):
        config = PipelineConfig()
        config.device.rgb_width = 320
        config.device.rgb_height = 240
        pipeline = SensorPipeline(config)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(pipeline.start())
            session = Path(
                pipeline.start_recording(
                    RecordingOptions(tmp, True, False, True)
                )
            )
            time.sleep(0.20)
            pipeline.stop_recording()
            pipeline.stop()
            self.assertTrue((session / "depth.avi").exists())
            meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["saved_depth_frames"], 0)
            self.assertEqual(meta["saved_skeleton_frames"], 0)

    def test_skeleton_recording_uses_real_cadence_and_marks_reuse(self):
        pipeline = SensorPipeline(PipelineConfig())
        pipeline._stub_mode = False
        pipeline._recorder = mock.Mock()
        joints = [(0.1, 0.2, 1.0, 0.9, True)] * 22
        pipeline._record_skeleton(
            joints, 1_000_000_000, frame_id=101, bbox_mode="detect")
        pipeline._record_skeleton(
            joints, 1_080_000_000, frame_id=104, bbox_mode="pose_reuse")
        first, second = pipeline._recorder.record.call_args_list
        self.assertEqual(first.kwargs["frame_id"], 101)
        self.assertEqual(first.kwargs["dt_seconds"], 0.0)
        self.assertEqual(second.kwargs["frame_id"], 104)
        self.assertAlmostEqual(second.kwargs["dt_seconds"], 0.08)
        self.assertEqual(second.kwargs["bbox_mode"], "pose_reuse")

    def test_session_report_is_generated_from_recording(self):
        config = PipelineConfig()
        pipeline = SensorPipeline(config)
        with tempfile.TemporaryDirectory() as tmp:
            pipeline.start()
            session = Path(pipeline.start_recording(tmp))
            time.sleep(0.20)
            pipeline.stop_recording()
            pipeline.stop()
            (session / "session_ui_meta.json").write_text(
                json.dumps({
                    "patient_name": "测试对象",
                    "course_name": "测试课程",
                    "elapsed_seconds": 12,
                    "finished": True,
                    "engine_mode": "stub",
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            action_report = session / "actions" / "01_M1_m01" / "report" / "offline_action_report.html"
            action_report.parent.mkdir(parents=True)
            action_report.write_text("<html>M1</html>", encoding="utf-8")
            (session / "course_summary.json").write_text(
                json.dumps({
                    "course_name": "测试课程",
                    "actions": [{
                        "action_id": "M1",
                        "name_cn": "测试动作",
                        "target_reps": 8,
                        "actual_reps": 8,
                        "average_score": 86.5,
                        "report_path": str(action_report),
                    }],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            report = Path(generate_session_report(
                str(session), str(session / "skeleton_3d.csv")))
            self.assertTrue(report.exists())
            content = report.read_text(encoding="utf-8")
            self.assertIn("测试对象", content)
            self.assertIn("有效关节比例", content)
            self.assertIn("测试动作", content)
            self.assertIn("86.5", content)
            self.assertIn("查看动作报告", content)
            self.assertIn('name="stroke-report-version" content="4"', content)

    def test_session_report_links_expected_action_report_before_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            expected = session / "actions" / "01_M8_test" / "report" / "offline_action_report.html"
            (session / "course_summary.json").write_text(
                json.dumps({
                    "course_name": "链接测试",
                    "actions": [{
                        "action_id": "M8",
                        "name_cn": "站立肩伸展",
                        "report_path": str(expected),
                    }],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            report = Path(generate_session_report(str(session), str(session / "missing.csv")))
            content = report.read_text(encoding="utf-8")
            self.assertIn("查看动作报告", content)
            self.assertIn(expected.resolve().as_uri(), content)

    def test_skeleton_report_fps_uses_timestamps_and_keeps_roi_reuse_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skeleton_3d_detailed.csv"
            path.write_text(
                "timestamp_ns,dt_seconds,00_joint_x,00_joint_y,00_joint_z\n"
                + "".join(
                    f"{1_000_000_000 + index * 80_000_000},0.033,1,2,3\n"
                    for index in range(21)
                ),
                encoding="utf-8",
            )
            stats = analyze_skeleton_csv(str(path))
            self.assertAlmostEqual(stats["estimated_fps"], 12.5, places=1)
            self.assertAlmostEqual(stats["duration_seconds"], 1.6, places=1)

    def test_session_report_contains_professional_multi_device_emg_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            action_dir = session / "actions" / "01_M1_test"
            first = action_dir / "emg_devices" / "01_肱二头肌"
            second = action_dir / "emg_devices" / "02_肱三头肌"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            (action_dir / "emg_devices.json").write_text(json.dumps({
                "version": 1,
                "devices": [
                    {"device_id": "emg-1", "placement": "肱二头肌", "ble_address": "AA:01",
                     "directory": "emg_devices/01_肱二头肌"},
                    {"device_id": "emg-2", "placement": "肱三头肌", "ble_address": "AA:02",
                     "directory": "emg_devices/02_肱三头肌"},
                ],
            }, ensure_ascii=False), encoding="utf-8")
            header = "timestamp_ns,seq,ch,rms,zcr,cv,fatigue_index,state\n"
            first_rows = []
            second_rows = []
            for index in range(12):
                timestamp = 1_000_000_000 + index * 100_000_000
                state = "REST" if index < 2 else ("FATIGUE" if index > 9 else "SMOOTH_FLEX")
                first_rows.append(f"{timestamp},{index},0,{20 + index * 3},0.1,0.2,0.3,{state}\n")
                second_rows.append(f"{timestamp + 20_000_000},{index},0,{14 + index * 2},0.1,0.3,0.2,{state}\n")
            (first / "emg_features.csv").write_text(header + "".join(first_rows), encoding="utf-8")
            (second / "emg_features.csv").write_text(header + "".join(second_rows), encoding="utf-8")
            raw_header = "timestamp_ns,packet_seq,sample_index,ch0,ch1,source_mode\n"
            (first / "emg_raw.csv").write_text(
                raw_header + "1000000000,1,0,100,,real\n1100000000,2,0,120,,real\n",
                encoding="utf-8")
            (second / "emg_raw.csv").write_text(
                raw_header + "1020000000,1,0,80,,real\n1120000000,2,0,90,,real\n",
                encoding="utf-8")
            (session / "course_summary.json").write_text(json.dumps({
                "course_name": "双肌群测试",
                "actions": [{"action_id": "M1", "name_cn": "屈伸测试",
                             "actual_reps": 5, "target_reps": 5,
                             "action_dir": str(action_dir)}],
            }, ensure_ascii=False), encoding="utf-8")

            report = Path(generate_session_report(str(session), str(session / "missing.csv")))
            content = report.read_text(encoding="utf-8")
            self.assertIn("多部位肌电概览", content)
            self.assertIn("双通道协同分析", content)
            self.assertIn("动作 × 部位肌电热力图", content)
            self.assertIn("肱二头肌", content)
            self.assertIn("肱三头肌", content)
            self.assertIn("RMS 包络相关", content)
            self.assertIn("<svg", content)


class ConfigWorkflowTests(unittest.TestCase):
    def test_course_repository_preserves_original_validation_sort_and_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "courses.json"
            path.write_text(json.dumps({"courses": [{
                "course_id": "upper_limb_shoulder_rom_basic",
                "course_name": "肩部",
                "actions": [
                    {"order": 2, "action_id": "M8", "target_reps": 3},
                    {"order": 1, "action_id": "M7", "target_reps": 4},
                ],
            }]}), encoding="utf-8")
            repo = CourseRepository()
            self.assertTrue(repo.load(str(path)), repo.last_error)
            self.assertEqual(
                [action.action_id for action in repo.courses[0].actions], ["M7", "M8"])
            self.assertIsNotNone(repo.find_by_id("shoulder_basic"))

            path.write_text(json.dumps({"courses": [{
                "course_id": "bad", "course_name": "bad",
                "actions": [{"order": 1, "action_id": "M11", "target_reps": 1}],
            }]}), encoding="utf-8")
            self.assertFalse(repo.load(str(path)))
            self.assertEqual(repo.courses, [])
            self.assertIn("M1-M10", repo.last_error)

    def test_fallback_yaml_parser_handles_nesting_and_empty_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "device.yaml"
            path.write_text(
                'device:\n  uri: ""\n  enabled: true\n  size:\n    width: 640\n',
                encoding="utf-8",
            )
            data = _load_yaml(path)
            self.assertEqual(data["device"]["uri"], "")
            self.assertTrue(data["device"]["enabled"])
            self.assertEqual(data["device"]["size"]["width"], 640)

    def test_user_config_can_be_persisted(self):
        config = PipelineConfig()
        config.selected_course_id = "lower_limb_balance_transfer_basic"
        config.patient_name = "匿名测试"
        config.patient_id = "P-TEST"
        config.patient_gender = "女"
        config.patient_age = 61
        config.patient_diagnosis = "上肢康复测试"
        with tempfile.TemporaryDirectory() as tmp:
            output = save_pipeline_config(config, Path(tmp) / "config.json")
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["patient_name"], "匿名测试")
            self.assertEqual(data["patient_id"], "P-TEST")
            self.assertEqual(data["patient_gender"], "女")
            self.assertEqual(data["patient_age"], 61)
            self.assertEqual(data["patient_diagnosis"], "上肢康复测试")
            self.assertEqual(data["selected_course_id"], config.selected_course_id)

    def test_multi_emg_config_round_trip_and_legacy_address_migration(self):
        config = PipelineConfig()
        config.emg.device_count = 2
        config.emg.devices = [
            EmgDeviceConfig("emg_1", "左前臂", "AA:BB:CC:DD:01"),
            EmgDeviceConfig("emg_2", "右小腿", "AA:BB:CC:DD:02"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output = save_pipeline_config(config, Path(tmp) / "config.json")
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["emg"]["device_count"], 2)
            self.assertEqual(data["emg"]["devices"][1]["placement"], "右小腿")

            root = Path(tmp) / "legacy"
            (root / "configs").mkdir(parents=True)
            (root / "configs" / "emg.yaml").write_text(
                'capture_backend: "bluez"\nble_address: "AA:BB:CC:DD:99"\n',
                encoding="utf-8",
            )
            with mock.patch.dict(
                "os.environ",
                {"STROKE_USER_CONFIG": str(root / "missing-user.json")},
                clear=False,
            ):
                loaded = load_pipeline_config(root)
            self.assertEqual(loaded.emg.device_count, 1)
            self.assertEqual(loaded.emg.devices[0].ble_address, "AA:BB:CC:DD:99")

    def test_pre_filter_default_thresholds_are_migrated_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            user_path = root / "config.user.json"
            user_path.write_text(
                json.dumps({"emg": {
                    "noise_threshold": 15.0,
                    "active_threshold": 800.0,
                }}),
                encoding="utf-8",
            )
            with mock.patch.dict(
                "os.environ", {"STROKE_USER_CONFIG": str(user_path)}, clear=False
            ):
                migrated = load_pipeline_config(root)
            self.assertEqual(migrated.emg.noise_threshold, 12.0)
            self.assertEqual(migrated.emg.active_threshold, 600.0)

            user_path.write_text(
                json.dumps({"emg": {
                    "signal_filter_enabled": False,
                    "noise_threshold": 15.0,
                    "active_threshold": 800.0,
                }}),
                encoding="utf-8",
            )
            with mock.patch.dict(
                "os.environ", {"STROKE_USER_CONFIG": str(user_path)}, clear=False
            ):
                explicit = load_pipeline_config(root)
            self.assertEqual(explicit.emg.noise_threshold, 15.0)
            self.assertEqual(explicit.emg.active_threshold, 800.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
