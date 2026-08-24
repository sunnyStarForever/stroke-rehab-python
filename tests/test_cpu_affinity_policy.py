import unittest
from pathlib import Path
from unittest.mock import patch

from rehab_engine import PipelineConfig
from rehab_engine.sensor_pipeline import SensorPipeline
from rehab_engine import sensor_pipeline


class CpuAffinityPolicyTests(unittest.TestCase):
    def test_board_launcher_uses_scheme_b_process_affinity(self):
        launcher = (Path(__file__).resolve().parent.parent / "run_board.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("exec taskset -c 0,2,3", launcher)
        self.assertIn("STROKE_INFERENCE_CPUS=2,3", launcher)
        self.assertIn("OMP_PROC_BIND=false", launcher)
        self.assertIn("unset OMP_PLACES GOMP_CPU_AFFINITY", launcher)
        self.assertNotIn("exec taskset -c 2,3", launcher)

    def test_native_bridges_pin_the_two_ncnn_team_members(self):
        native = Path(__file__).resolve().parent.parent / "native"
        for name in ("ncnn_detector_bridge.cpp", "rtmpose_ncnn_bridge.cpp"):
            source = (native / name).read_text(encoding="utf-8")
            self.assertIn("CPU_SET(2 + omp_get_thread_num()", source)
            self.assertIn("pthread_setaffinity_np", source)

    def test_pipeline_worker_uses_cpu2(self):
        config = PipelineConfig()
        config.pose.enable_cpu_affinity = True
        config.pose.sync_or_ui_cpu = 2
        pipeline = SensorPipeline(config)
        with patch.object(
            sensor_pipeline._os, "sched_setaffinity", create=True
        ) as setter, patch.object(
            sensor_pipeline._os, "sched_getaffinity", return_value={2}, create=True
        ):
            pipeline._worker_loop()
        setter.assert_called_once_with(0, {2})

    def test_inference_worker_uses_only_cpu2_and_cpu3(self):
        config = PipelineConfig()
        config.pose.enable_cpu_affinity = True
        config.pose.inference_cpu_affinity = (2, 3)
        pipeline = SensorPipeline(config)
        with patch.object(
            sensor_pipeline._os, "sched_setaffinity", create=True
        ) as setter, patch.object(
            sensor_pipeline._os, "sched_getaffinity", return_value={2, 3}, create=True
        ):
            pipeline._pose_inference_loop()
        setter.assert_called_once_with(0, {2, 3})

    def test_cpu1_is_absent_from_all_application_roles(self):
        config = PipelineConfig()
        self.assertEqual(config.pose.sync_or_ui_cpu, 2)
        self.assertEqual(tuple(config.pose.inference_cpu_affinity), (2, 3))
        self.assertEqual(config.device.rgb_capture_cpu, 0)
        self.assertEqual(config.device.depth_capture_cpu, 0)
        self.assertNotIn(1, tuple(config.pose.inference_cpu_affinity))


if __name__ == "__main__":
    unittest.main(verbosity=2)
