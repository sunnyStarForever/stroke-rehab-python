import threading
import time
import tempfile
import unittest
import subprocess
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from rehab_engine.course import Course, CourseAction, CourseRunner, RunnerState
from rehab_engine.scoring import (
    ScoreBridge,
    ScoreResult,
    OfflineReportRunner,
    ScoringCsvRecorder,
    ScoringSkeletonAdapter,
    _find_scoring_engine,
    _find_offline_scoring_engine,
    _parse_score_result,
)


class ScoringSkeletonAdapterTests(unittest.TestCase):
    def test_coordinate_transform_and_original_joint_fallbacks(self):
        joints = [
            SimpleNamespace(x=float(i), y=float(i + 10), z=float(i + 20), valid=True)
            for i in range(22)
        ]
        for index in (5, 6, 10, 17, 21):
            joints[index].valid = False

        converted = ScoringSkeletonAdapter.convert(joints)
        self.assertEqual(converted[0], [0.0, -10.0, -20.0])
        self.assertEqual(converted[5], [4.5, -14.5, -24.5])
        self.assertEqual(converted[6], [5.0, -15.0, -25.0])
        self.assertEqual(converted[10], [7.0, -17.0, -27.0])
        self.assertEqual(converted[17], converted[16])
        self.assertEqual(converted[21], converted[20])
        self.assertEqual(ScoringSkeletonAdapter.valid_joint_count(joints), 17)

    def test_non_finite_and_explicit_invalid_joints_are_rejected(self):
        joints = [[1.0, 2.0, 3.0, True] for _ in range(22)]
        joints[0][0] = float("nan")
        joints[1][3] = False
        self.assertEqual(ScoringSkeletonAdapter.valid_joint_count(joints), 20)


class ScoreProtocolTests(unittest.TestCase):
    def test_nested_last_cycle_matches_score_server_contract(self):
        result = _parse_score_result({
            "status": "new_completed_cycle",
            "count": 4,
            "completed_count": 3,
            "last_cycle": {
                "rep_id": 3,
                "overall_score": 88.5,
                "dimension_scores": {
                    "amplitude_score": 81,
                    "smoothness_score": 82,
                    "trunk_score": 83,
                    "symmetry_score": 84,
                    "rhythm_score": 85,
                },
            },
        })
        self.assertEqual(result.count, 4)
        self.assertEqual(result.completed_count, 3)
        self.assertEqual(result.rep_id, 3)
        self.assertEqual(result.overall_score, 88.5)
        self.assertEqual(
            [result.amplitude_score, result.smoothness_score, result.trunk_score,
             result.symmetry_score, result.rhythm_score],
            [81, 82, 83, 84, 85],
        )

    def test_runner_limits_count_jump_and_averages_only_completed_cycles(self):
        runner = CourseRunner()
        completed = []
        runner.on_action_completed = lambda action, reps, score: completed.append((reps, score))
        runner.start_course(Course(actions=[CourseAction(action_id="M1", target_reps=3)]))

        runner.on_score_updated(ScoreResult(status="waiting", count=9, overall_score=1))
        self.assertEqual(runner.state, RunnerState.TRAINING)
        runner.on_score_updated(ScoreResult(
            status="new_completed_cycle", count=9, completed_count=1,
            rep_id=1, overall_score=80))
        self.assertEqual(runner.state, RunnerState.TRAINING)
        runner.on_score_updated(ScoreResult(
            status="new_completed_cycle", count=9, completed_count=2,
            rep_id=2, overall_score=100))

        self.assertEqual(runner.state, RunnerState.FINISHED)
        self.assertEqual(completed, [(3, 90.0)])

    def test_fixed_reference_mapping_uses_raw_metrics_not_session_rank(self):
        def parse(symmetry):
            return _parse_score_result({
                "status": "new_completed_cycle", "action_id": "M7",
                "count": 2, "completed_count": 1,
                "last_cycle": {
                    "rep_id": 1,
                    "overall_score": 0,
                    "dimension_scores": {},
                    "raw_metrics": {
                        "amplitude_metric_rom_deg": 139.0,
                        "smoothness_metric": 0.08,
                        "trunk_stability_metric": 0.70,
                        "symmetry_metric_deg": symmetry,
                        "rhythm_metric_duration_dev": 0.05,
                    },
                },
            })
        first = parse(3.14)
        second = parse(3.19)
        self.assertTrue(first.score_valid)
        self.assertGreater(first.symmetry_score, 95.0)
        self.assertAlmostEqual(first.symmetry_score, second.symmetry_score, places=6)

    def test_quality_rejected_cycle_is_not_exposed_as_zero_score(self):
        result = _parse_score_result({
            "status": "new_completed_cycle", "action_id": "M7",
            "count": 2, "completed_count": 1,
            "last_cycle": {
                "rep_id": 1,
                "score_valid": False,
                "invalid_reasons": ["too_many_reused_frames"],
                "overall_score": 0,
                "dimension_scores": {},
                "raw_metrics": {},
            },
        })
        self.assertFalse(result.score_valid)
        self.assertEqual(result.overall_score, 0.0)
        self.assertEqual(result.smoothness_score, 0.0)

    def test_runner_does_not_average_quality_rejected_cycle(self):
        runner = CourseRunner()
        runner.start_course(Course(actions=[CourseAction(action_id="M7", target_reps=3)]))
        runner.on_score_updated(ScoreResult(
            status="new_completed_cycle", count=1, completed_count=1,
            rep_id=1, overall_score=0, score_valid=False))
        self.assertEqual(runner._score_samples, 0)

    def test_runner_replaces_scores_and_removes_rolled_back_cycles(self):
        runner = CourseRunner()
        completed = []
        runner.on_action_completed = lambda action, reps, score: completed.append((reps, score))
        runner.start_course(Course(actions=[CourseAction(action_id="M7", target_reps=3)]))
        runner.on_score_updated(ScoreResult(status="new_completed_cycle", count=1, completed_count=1, rep_id=1, overall_score=80))
        runner.on_score_updated(ScoreResult(status="new_completed_cycle", count=2, completed_count=1, rep_id=1, overall_score=60))
        runner.on_score_updated(ScoreResult(status="new_completed_cycle", count=2, completed_count=2, rep_id=2, overall_score=100))
        runner.on_score_updated(ScoreResult(status="no_new_cycle", count=1, completed_count=1))
        runner.on_score_updated(ScoreResult(status="new_completed_cycle", count=2, completed_count=2, rep_id=2, overall_score=70))
        runner.on_score_updated(ScoreResult(status="no_new_cycle", count=3, completed_count=2))
        self.assertEqual(completed, [(3, 65.0)])


class ActionArtifactTests(unittest.TestCase):
    def test_scoring_csv_matches_original_wide_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = ScoringCsvRecorder()
            self.assertTrue(recorder.start(tmp))
            joints = [[i + 0.1, i + 0.2, i + 0.3] for i in range(22)]
            self.assertTrue(recorder.append(7, joints))
            recorder.stop()
            path = Path(tmp) / "skeleton3d.csv"
            rows = path.read_text(encoding="utf-8").splitlines()
            header = rows[0].split(",")
            self.assertEqual(header[:4], [
                "frame_idx", "00_waist_x", "00_waist_y", "00_waist_z"])
            self.assertEqual(header[-3:], ["21_r_toe_x", "21_r_toe_y", "21_r_toe_z"])
            self.assertEqual(len(header), 67)
            self.assertEqual(rows[1].split(",")[:4], [
                "7", "0.100000", "0.200000", "0.300000"])

    def test_offline_runner_generates_real_report_from_shipped_m1_data(self):
        engine = _find_offline_scoring_engine()
        self.assertIsNotNone(engine)
        source = engine / "data" / "processed" / "M1" / "skeleton3d.csv"
        self.assertTrue(source.exists())
        with tempfile.TemporaryDirectory() as tmp:
            runner = OfflineReportRunner()
            done = threading.Event()
            ready = []
            errors = []
            runner.on_ready = lambda path: (ready.append(path), done.set())
            runner.on_error = lambda message: (errors.append(message), done.set())
            self.assertTrue(runner.run(str(source), "M1", tmp, 20.0))
            self.assertTrue(done.wait(60.0), "offline report timed out in test")
            self.assertFalse(errors, errors)
            self.assertTrue(ready and Path(ready[0]).exists(), ready)

    def test_offline_runner_uses_arm_safe_default_timeout(self):
        class SlowProcess:
            def __init__(self):
                self.timeouts = []
                self.killed = False

            def communicate(self, timeout=None):
                self.timeouts.append(timeout)
                if len(self.timeouts) == 1:
                    raise subprocess.TimeoutExpired("offline-report", timeout)
                return "", ""

            def kill(self):
                self.killed = True

        runner = OfflineReportRunner()
        process = SlowProcess()
        errors = []
        runner.on_error = errors.append
        runner._generation = 1
        runner._process = process
        with patch.dict("os.environ", {}, clear=False):
            runner._wait_for_report(process, 1, "unused")
        self.assertEqual(process.timeouts[0], 180.0)
        self.assertTrue(process.killed)
        self.assertEqual(errors, ["Report generation timed out after 180 seconds"])

    def test_offline_runner_accepts_completed_html_when_cli_ack_is_lost(self):
        class LostAckProcess:
            returncode = -1

            def communicate(self, timeout=None):
                return "", "[INFO] Matplotlib 中文字体使用: Noto Sans CJK SC"

        with tempfile.TemporaryDirectory() as tmp:
            html_path = Path(tmp) / "offline_action_report.html"
            html_path.write_text("x" * 2048, encoding="utf-8")
            runner = OfflineReportRunner()
            process = LostAckProcess()
            ready = []
            errors = []
            runner.on_ready = ready.append
            runner.on_error = errors.append
            runner._generation = 1
            runner._process = process
            runner._wait_for_report(process, 1, tmp)
            self.assertEqual(ready, [str(html_path.resolve())])
            self.assertFalse(errors)


class ScoreBridgeIntegrationTests(unittest.TestCase):
    def test_runtime_fps_update_command_is_not_exposed(self):
        self.assertFalse(hasattr(ScoreBridge, "set_fps"))
        bridge = ScoreBridge()
        with patch.object(bridge, "_send_command", return_value=True) as send:
            bridge.reset()
            self.assertTrue(bridge.set_action("M2", 17.5))
            self.assertTrue(bridge.request_debug_state())
        commands = [call.args[0] for call in send.call_args_list]
        self.assertNotIn("set_fs", {command.get("cmd") for command in commands})
        self.assertEqual(
            commands,
            [
                {"cmd": "reset"},
                {"cmd": "set_action", "action": "M2", "fs": 17.5},
                {"cmd": "get_debug_state"},
            ],
        )

    def test_start_and_action_switch_preserve_existing_fps_inputs(self):
        bridge = ScoreBridge()
        process = SimpleNamespace(poll=lambda: None)
        thread = MagicMock()
        with (
            patch("rehab_engine.scoring.subprocess.Popen", return_value=process) as popen,
            patch("rehab_engine.scoring.threading.Thread", return_value=thread),
            patch.object(bridge._ready_event, "wait", return_value=True),
        ):
            self.assertTrue(bridge.start("M1", 18.5))

        command = popen.call_args.args[0]
        self.assertEqual(command[command.index("--fs") + 1], "18.5")
        with patch.object(bridge, "_send_command", return_value=True) as send:
            self.assertTrue(bridge.set_action("M3", 16.0))
        send.assert_called_once_with(
            {"cmd": "set_action", "action": "M3", "fs": 16.0}
        )

    def test_submit_accepts_five_valid_joints(self):
        bridge = ScoreBridge()
        bridge._running = True
        bridge._process = object()
        joints = [
            [float(i + 1), float(i + 2), float(i + 3), i < 5]
            for i in range(22)
        ]
        with patch.object(bridge, "_send_command", return_value=True) as send:
            self.assertTrue(bridge.submit_skeleton(1, 123456789, joints))
        send.assert_called_once()

    def test_submit_rejects_fewer_than_five_valid_joints(self):
        bridge = ScoreBridge()
        joints = [
            [float(i + 1), float(i + 2), float(i + 3), i < 4]
            for i in range(22)
        ]
        with patch.object(bridge, "_send_command", return_value=True) as send:
            self.assertFalse(bridge.submit_skeleton(1, 123456789, joints))
        send.assert_not_called()

    def test_frames_are_buffered_during_slow_startup(self):
        bridge = ScoreBridge()
        bridge._starting = True
        bridge._requested_action_id = "M7"
        bridge._cancel_start.clear()
        joints = [[float(i + 1), float(i + 2), float(i + 3), True]
                  for i in range(22)]
        self.assertTrue(bridge.submit_skeleton(1, 123456789, joints))
        self.assertEqual(bridge.pending_frame_count, 1)
        self.assertFalse(bridge.is_running)

    def test_ready_transition_flushes_buffered_frames(self):
        bridge = ScoreBridge()
        process = SimpleNamespace(
            poll=lambda: None,
            stdin=StringIO(),
            stdout=StringIO(),
            stderr=StringIO(),
        )
        joints = [[float(i + 1), float(i + 2), float(i + 3), True]
                  for i in range(22)]

        def wait_and_buffer(*_args, **_kwargs):
            self.assertTrue(bridge.submit_skeleton(3, 987654321, joints))
            return True

        with (
            patch("rehab_engine.scoring.subprocess.Popen", return_value=process),
            patch("rehab_engine.scoring.threading.Thread", return_value=MagicMock()),
            patch.object(bridge._ready_event, "wait", side_effect=wait_and_buffer),
        ):
            self.assertTrue(bridge.start("M7", 20.0))

        payloads = [line for line in process.stdin.getvalue().splitlines() if line]
        self.assertEqual(len(payloads), 1)
        self.assertIn('"cmd": "frame"', payloads[0])
        self.assertEqual(bridge.pending_frame_count, 0)
        self.assertTrue(bridge.is_running)

    def test_startup_stderr_is_kept_before_ready_handshake(self):
        bridge = ScoreBridge(ready_timeout_seconds=20.0)
        proc = SimpleNamespace(stderr=iter(["loading model\n"]))
        bridge._process = proc
        with patch("rehab_engine.scoring.logger.warn") as warn:
            bridge._read_stderr(proc)
        self.assertEqual(list(bridge._stderr_tail), ["loading model"])
        warn.assert_called_once_with("[ScoreBridge stderr] loading model")

    def test_shipped_server_is_found_and_async_frame_response_arrives(self):
        self.assertIsNotNone(_find_scoring_engine())
        bridge = ScoreBridge()
        received = []
        errors = []
        done = threading.Event()
        bridge.on_score_updated = lambda result: (received.append(result), done.set())
        bridge.on_error = errors.append
        try:
            self.assertTrue(bridge.start("M1", 20.0), errors)
            joints = [[float(i + 1), float(i + 2), float(i + 3), True] for i in range(22)]
            started = time.monotonic()
            self.assertTrue(bridge.submit_skeleton(1, 123456789, joints))
            self.assertLess(time.monotonic() - started, 0.5)
            self.assertTrue(done.wait(5.0), errors)
            self.assertTrue(received[0].status)
        finally:
            bridge.stop()

    def test_invalid_action_is_rejected_before_process_start(self):
        bridge = ScoreBridge()
        errors = []
        bridge.on_error = errors.append
        self.assertFalse(bridge.start("shoulder_basic"))
        self.assertIn("课程ID", errors[-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
