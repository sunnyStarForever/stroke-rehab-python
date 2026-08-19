import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rehab_engine import PoseConfig
from rehab_engine.config_loader import load_pipeline_config
from rehab_engine.inference import PersonDetector
from rehab_engine import ncnn_runtime


class _CFunction:
    def __init__(self, function):
        self.function = function
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.function(*args)


class _FakeLibrary:
    def __init__(self):
        self.stroke_ncnn_create = _CFunction(lambda *_args: 1)
        self.stroke_ncnn_last_error = _CFunction(lambda _handle: b"")
        self.stroke_ncnn_destroy = _CFunction(lambda _handle: None)
        self.stroke_ncnn_infer = _CFunction(self._infer)

    @staticmethod
    def _infer(_handle, _input, channels, height, width, output, capacity):
        if (channels, height, width, capacity) != (3, 256, 256, 5 * 1344):
            return -1
        np.ctypeslib.as_array(output, shape=(capacity,))[:] = 0.25
        return 0


class NcnnRuntimeTests(unittest.TestCase):
    def test_old_user_preferences_cannot_override_ncnn_deployment_invariants(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            (root / "configs" / "device.yaml").write_text(
                "pose:\n  detector_backend: ncnn\n  detector_input_size: 320\n",
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"STROKE_USER_CONFIG": str(root / "missing.json")}):
                config = load_pipeline_config(project_root=root)
            self.assertEqual(config.pose.detector_input_size, 256)
            self.assertEqual(config.pose.detector_ncnn_threads, 2)
            self.assertEqual(config.pose.pose_ncnn_threads, 2)
            self.assertEqual(config.pose.pose_backend, "ncnn")
            self.assertEqual(tuple(config.pose.inference_cpu_affinity), (2, 3))
            self.assertFalse(config.record_rgb_video_by_default)

    def test_pose_backend_environment_override_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            (root / "configs" / "device.yaml").write_text("pose: {}\n", encoding="utf-8")
            with patch.dict(
                "os.environ",
                {
                    "STROKE_USER_CONFIG": str(root / "missing.json"),
                    "STROKE_POSE_BACKEND": "ort",
                },
            ):
                config = load_pipeline_config(project_root=root)
            self.assertEqual(config.pose.pose_backend, "ort")

    def test_session_exposes_ort_compatible_fixed_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            param = root / "model.param"
            binary = root / "model.bin"
            param.write_text("7767517\n", encoding="utf-8")
            binary.write_bytes(b"model")
            session = ncnn_runtime.NcnnSession(
                str(param), str(binary), str(root / "bridge.so"), library=_FakeLibrary()
            )
            output = session.run(["out0"], {
                "in0": np.zeros((1, 3, 256, 256), dtype=np.float32)
            })[0]
            self.assertEqual(output.shape, (1, 5, 1344))
            self.assertEqual(session.runtime_info["threads"], 2)
            self.assertAlmostEqual(float(output.mean()), 0.25)

    def test_detector_rejects_non_256_ncnn_configuration(self):
        config = PoseConfig(detector_backend="ncnn", detector_input_size=224)
        detector = PersonDetector(config)
        self.assertFalse(detector.initialize(""))
        self.assertIn("input_size=256", detector.last_error)

    def test_affinity_requires_and_verifies_cpu_2_3(self):
        with patch.object(
            ncnn_runtime.os, "sched_getaffinity", side_effect=[{2}, {2, 3}],
            create=True,
        ), patch.object(ncnn_runtime.os, "sched_setaffinity", create=True) as setter:
            result = ncnn_runtime.apply_inference_affinity((2, 3), strict=True)
        setter.assert_called_once_with(0, {2, 3})
        self.assertEqual(result["previous"], [2])
        self.assertTrue(result["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
