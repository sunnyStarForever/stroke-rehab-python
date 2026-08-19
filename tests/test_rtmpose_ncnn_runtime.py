import tempfile
import unittest
from pathlib import Path

import numpy as np

from rehab_engine.rtmpose_ncnn_runtime import RtmposeNcnnSession


class _CFunction:
    def __init__(self, function):
        self.function = function
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.function(*args)


class _FakePoseLibrary:
    def __init__(self, infer_code=0, nonfinite=False):
        self.infer_code = infer_code
        self.nonfinite = nonfinite
        self.destroy_count = 0
        self.stroke_rtmpose_ncnn_create = _CFunction(lambda *_args: 7)
        self.stroke_rtmpose_ncnn_last_error = _CFunction(lambda _handle: b"fake failure")
        self.stroke_rtmpose_ncnn_destroy = _CFunction(self._destroy)
        self.stroke_rtmpose_ncnn_infer = _CFunction(self._infer)

    def _destroy(self, _handle):
        self.destroy_count += 1

    def _infer(
        self, _handle, _input, channels, height, width,
        simcc_x, x_capacity, simcc_y, y_capacity,
    ):
        if (channels, height, width, x_capacity, y_capacity) != (
            3, 256, 192, 26 * 384, 26 * 512,
        ):
            return -9
        x = np.ctypeslib.as_array(simcc_x, shape=(x_capacity,))
        y = np.ctypeslib.as_array(simcc_y, shape=(y_capacity,))
        x[:] = 0.25
        y[:] = 0.5
        if self.nonfinite:
            x[0] = np.nan
        return self.infer_code


class RtmposeNcnnRuntimeTests(unittest.TestCase):
    def _session(self, library=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        param = root / "pose.param"
        binary = root / "pose.bin"
        param.write_text("7767517\n", encoding="utf-8")
        binary.write_bytes(b"model")
        session = RtmposeNcnnSession(
            str(param), str(binary), str(root / "bridge.so"),
            library=library or _FakePoseLibrary(),
        )
        self.addCleanup(session.close)
        return session

    def test_session_exposes_fixed_contract_and_outputs(self):
        session = self._session()
        outputs = session.run(
            ["simcc_x", "simcc_y"],
            {"input": np.zeros((1, 3, 256, 192), dtype=np.float32)},
        )
        self.assertEqual([item.name for item in session.get_inputs()], ["input"])
        self.assertEqual([item.name for item in session.get_outputs()], ["simcc_x", "simcc_y"])
        self.assertEqual(outputs[0].shape, (1, 26, 384))
        self.assertEqual(outputs[1].shape, (1, 26, 512))
        self.assertAlmostEqual(float(outputs[0].mean()), 0.25)
        self.assertAlmostEqual(float(outputs[1].mean()), 0.5)
        self.assertEqual(session.runtime_info["threads"], 2)

    def test_close_is_idempotent_and_closed_session_rejects_inference(self):
        library = _FakePoseLibrary()
        session = self._session(library)
        session.close()
        session.close()
        self.assertEqual(library.destroy_count, 1)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            session.run(
                ["simcc_x", "simcc_y"],
                {"input": np.zeros((1, 3, 256, 192), dtype=np.float32)},
            )

    def test_rejects_wrong_shape_nonfinite_input_and_nonfinite_output(self):
        session = self._session()
        with self.assertRaisesRegex(ValueError, "expected"):
            session.run(
                ["simcc_x", "simcc_y"],
                {"input": np.zeros((1, 3, 192, 256), dtype=np.float32)},
            )
        tensor = np.zeros((1, 3, 256, 192), dtype=np.float32)
        tensor[0, 0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            session.run(["simcc_x", "simcc_y"], {"input": tensor})
        bad = self._session(_FakePoseLibrary(nonfinite=True))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            bad.run(
                ["simcc_x", "simcc_y"],
                {"input": np.zeros((1, 3, 256, 192), dtype=np.float32)},
            )

    def test_bridge_error_and_missing_assets_are_explicit(self):
        session = self._session(_FakePoseLibrary(infer_code=-4))
        with self.assertRaisesRegex(RuntimeError, r"\(-4\).*fake failure"):
            session.run(
                ["simcc_x", "simcc_y"],
                {"input": np.zeros((1, 3, 256, 192), dtype=np.float32)},
            )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "param asset"):
                RtmposeNcnnSession(
                    str(root / "missing.param"), str(root / "missing.bin"),
                    str(root / "missing.so"), library=_FakePoseLibrary(),
                )

    def test_requires_exactly_two_threads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pose.param").write_text("7767517\n", encoding="utf-8")
            (root / "pose.bin").write_bytes(b"model")
            with self.assertRaisesRegex(RuntimeError, "exactly 2 threads"):
                RtmposeNcnnSession(
                    str(root / "pose.param"), str(root / "pose.bin"),
                    str(root / "bridge.so"), threads=1, library=_FakePoseLibrary(),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
