"""Strict PhyGCC NCNN session adapter for RTMPose Halpe26."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Optional

import numpy as np


INPUT_SHAPE = (1, 3, 256, 192)
SIMCC_X_SHAPE = (1, 26, 384)
SIMCC_Y_SHAPE = (1, 26, 512)
THREADS = 2


def _resolve_path(value: str, root: Optional[Path] = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (root or Path(__file__).resolve().parent.parent) / path
    return path.resolve()


def _affinity() -> Optional[list[int]]:
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        return sorted(int(cpu) for cpu in os.sched_getaffinity(0))
    except OSError:
        return None


class RtmposeNcnnSession:
    """ORT-shaped session backed by the board's RTMPose NCNN C ABI."""

    def __init__(
        self,
        param_path: str,
        bin_path: str,
        library_path: str,
        threads: int = THREADS,
        library: Any = None,
    ):
        if int(threads) != THREADS:
            raise RuntimeError(f"RTMPose NCNN requires exactly {THREADS} threads")
        self.param_path = _resolve_path(param_path)
        self.bin_path = _resolve_path(bin_path)
        self.library_path = _resolve_path(library_path)
        for label, path in (("param", self.param_path), ("bin", self.bin_path)):
            if not path.is_file():
                raise FileNotFoundError(f"RTMPose NCNN {label} asset not found: {path}")
        if library is None and not self.library_path.is_file():
            raise FileNotFoundError(f"RTMPose NCNN bridge not found: {self.library_path}")
        self._library = library if library is not None else ctypes.CDLL(str(self.library_path))
        self._configure_abi()
        self._handle = self._library.stroke_rtmpose_ncnn_create(
            os.fsencode(self.param_path), os.fsencode(self.bin_path), THREADS
        )
        if not self._handle:
            raise RuntimeError(self._last_error(None) or "RTMPose NCNN initialization failed")
        self.runtime_info = {
            "backend": "ncnn-phygcc-fp32",
            "input_shape": list(INPUT_SHAPE),
            "output_shapes": [list(SIMCC_X_SHAPE), list(SIMCC_Y_SHAPE)],
            "threads": THREADS,
            "param": str(self.param_path),
            "bin": str(self.bin_path),
            "library": str(self.library_path),
            "cpu_affinity": _affinity(),
        }

    @classmethod
    def from_config(cls, config: Any) -> "RtmposeNcnnSession":
        return cls(
            getattr(config, "pose_ncnn_param_path", "models/ncnn/rtmpose_halpe26_fp32.ncnn.param"),
            getattr(config, "pose_ncnn_bin_path", "models/ncnn/rtmpose_halpe26_fp32.ncnn.bin"),
            getattr(config, "pose_ncnn_library_path", "rehab_engine/libstroke_rtmpose_ncnn.so"),
            int(getattr(config, "pose_ncnn_threads", THREADS)),
        )

    def _configure_abi(self) -> None:
        self._library.stroke_rtmpose_ncnn_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
        ]
        self._library.stroke_rtmpose_ncnn_create.restype = ctypes.c_void_p
        self._library.stroke_rtmpose_ncnn_last_error.argtypes = [ctypes.c_void_p]
        self._library.stroke_rtmpose_ncnn_last_error.restype = ctypes.c_char_p
        self._library.stroke_rtmpose_ncnn_infer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._library.stroke_rtmpose_ncnn_infer.restype = ctypes.c_int
        self._library.stroke_rtmpose_ncnn_destroy.argtypes = [ctypes.c_void_p]
        self._library.stroke_rtmpose_ncnn_destroy.restype = None

    def _last_error(self, handle: Any) -> str:
        value = self._library.stroke_rtmpose_ncnn_last_error(handle)
        return value.decode("utf-8", errors="replace") if value else ""

    def get_inputs(self) -> list:
        return [SimpleNamespace(name="input", shape=list(INPUT_SHAPE), type="tensor(float)")]

    def get_outputs(self) -> list:
        return [
            SimpleNamespace(name="simcc_x", shape=list(SIMCC_X_SHAPE), type="tensor(float)"),
            SimpleNamespace(name="simcc_y", shape=list(SIMCC_Y_SHAPE), type="tensor(float)"),
        ]

    def get_providers(self) -> list[str]:
        return ["PhyGCCNCNNExecutionProvider"]

    def run(self, output_names: Iterable[str], feeds: dict) -> list[np.ndarray]:
        if self._handle is None:
            raise RuntimeError("RTMPose NCNN session is closed")
        if list(output_names) != ["simcc_x", "simcc_y"] or set(feeds) != {"input"}:
            raise ValueError("RTMPose NCNN requires input and simcc_x/simcc_y outputs")
        tensor = np.asarray(feeds["input"], dtype=np.float32)
        if tensor.shape != INPUT_SHAPE:
            raise ValueError(f"RTMPose NCNN expected {INPUT_SHAPE}, got {tensor.shape}")
        if not np.isfinite(tensor).all():
            raise ValueError("RTMPose NCNN input contains non-finite values")
        tensor = np.ascontiguousarray(tensor)
        simcc_x = np.empty(SIMCC_X_SHAPE, dtype=np.float32)
        simcc_y = np.empty(SIMCC_Y_SHAPE, dtype=np.float32)
        code = self._library.stroke_rtmpose_ncnn_infer(
            self._handle,
            tensor.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            INPUT_SHAPE[1], INPUT_SHAPE[2], INPUT_SHAPE[3],
            simcc_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), simcc_x.size,
            simcc_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), simcc_y.size,
        )
        if code != 0:
            raise RuntimeError(f"RTMPose NCNN inference failed ({code}): {self._last_error(self._handle)}")
        if not np.isfinite(simcc_x).all() or not np.isfinite(simcc_y).all():
            raise RuntimeError("RTMPose NCNN produced non-finite output")
        return [simcc_x, simcc_y]

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._library.stroke_rtmpose_ncnn_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
