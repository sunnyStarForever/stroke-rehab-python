"""Strict NCNN detector adapter for the E2000Q production runtime."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Optional, Sequence

import numpy as np


INPUT_SIZE = 256
THREADS = 2
OUTPUT_SHAPE = (1, 5, 1344)
BIG_CORES = (2, 3)


def _resolve_path(value: str, root: Optional[Path] = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (root or Path(__file__).resolve().parent.parent) / path
    return path.resolve()


def apply_inference_affinity(cpus: Sequence[int] = BIG_CORES, strict: bool = True) -> dict:
    """Pin the current process to the two FTC664 cores and verify the result."""
    requested = tuple(sorted({int(cpu) for cpu in cpus}))
    if requested != BIG_CORES:
        raise RuntimeError(f"production inference affinity must be {BIG_CORES}, got {requested}")
    if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
        if strict:
            raise RuntimeError("CPU affinity is unavailable on this platform")
        return {"requested": list(requested), "effective": None, "verified": False}
    previous = tuple(sorted(os.sched_getaffinity(0)))
    try:
        # OMP_PROC_BIND may already have narrowed the calling thread to CPU2.
        # That mask is not the same thing as the process/cgroup CPU allowance;
        # sched_setaffinity is the authoritative operation and may broaden it
        # back to both permitted FTC664 cores.
        os.sched_setaffinity(0, set(requested))
    except OSError as error:
        raise RuntimeError(
            f"unable to bind inference to FTC664 cores {requested}; "
            f"previous={previous}: {error}"
        ) from error
    effective = tuple(sorted(os.sched_getaffinity(0)))
    verified = effective == requested
    if strict and not verified:
        raise RuntimeError(f"failed to bind inference to {requested}; effective={effective}")
    return {
        "requested": list(requested),
        "previous": list(previous),
        "effective": list(effective),
        "verified": verified,
    }


class NcnnSession:
    """An ORT-shaped session backed by the board's PhyGCC NCNN shared bridge."""

    def __init__(
        self,
        param_path: str,
        bin_path: str,
        library_path: str,
        threads: int = THREADS,
        library: Any = None,
    ):
        if int(threads) != THREADS:
            raise RuntimeError(f"NCNN detector requires exactly {THREADS} threads")
        self.param_path = _resolve_path(param_path)
        self.bin_path = _resolve_path(bin_path)
        self.library_path = _resolve_path(library_path)
        for label, path in (("param", self.param_path), ("bin", self.bin_path)):
            if not path.is_file():
                raise FileNotFoundError(f"NCNN {label} asset not found: {path}")
        if library is None and not self.library_path.is_file():
            raise FileNotFoundError(f"NCNN bridge not found: {self.library_path}")
        self._library = library if library is not None else ctypes.CDLL(str(self.library_path))
        self._configure_abi()
        self._handle = self._library.stroke_ncnn_create(
            os.fsencode(self.param_path), os.fsencode(self.bin_path), THREADS
        )
        if not self._handle:
            raise RuntimeError(self._last_error(None) or "NCNN detector initialization failed")
        self.runtime_info = {
            "backend": "ncnn-phygcc-fp32",
            "input_shape": [1, 3, INPUT_SIZE, INPUT_SIZE],
            "output_shape": list(OUTPUT_SHAPE),
            "threads": THREADS,
            "param": str(self.param_path),
            "bin": str(self.bin_path),
            "library": str(self.library_path),
        }

    @classmethod
    def from_config(cls, config: Any) -> "NcnnSession":
        return cls(
            getattr(config, "detector_ncnn_param_path", "models/ncnn/distill_v8n_fp32.ncnn.param"),
            getattr(config, "detector_ncnn_bin_path", "models/ncnn/distill_v8n_fp32.ncnn.bin"),
            getattr(config, "detector_ncnn_library_path", "rehab_engine/libstroke_ncnn_detector.so"),
            int(getattr(config, "detector_ncnn_threads", THREADS)),
        )

    def _configure_abi(self) -> None:
        self._library.stroke_ncnn_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self._library.stroke_ncnn_create.restype = ctypes.c_void_p
        self._library.stroke_ncnn_last_error.argtypes = [ctypes.c_void_p]
        self._library.stroke_ncnn_last_error.restype = ctypes.c_char_p
        self._library.stroke_ncnn_infer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        self._library.stroke_ncnn_infer.restype = ctypes.c_int
        self._library.stroke_ncnn_destroy.argtypes = [ctypes.c_void_p]
        self._library.stroke_ncnn_destroy.restype = None

    def _last_error(self, handle: Any) -> str:
        value = self._library.stroke_ncnn_last_error(handle)
        return value.decode("utf-8", errors="replace") if value else ""

    def get_inputs(self) -> list:
        return [SimpleNamespace(name="in0", shape=[1, 3, INPUT_SIZE, INPUT_SIZE], type="tensor(float)")]

    def get_outputs(self) -> list:
        return [SimpleNamespace(name="out0", shape=list(OUTPUT_SHAPE), type="tensor(float)")]

    def get_providers(self) -> list:
        return ["PhyGCCNCNNExecutionProvider"]

    def run(self, output_names: Iterable[str], feeds: dict) -> list:
        if self._handle is None:
            raise RuntimeError("NCNN session is closed")
        if list(output_names) != ["out0"] or set(feeds) != {"in0"}:
            raise ValueError("NCNN detector requires output out0 and input in0")
        tensor = np.asarray(feeds["in0"], dtype=np.float32)
        if tensor.shape != (1, 3, INPUT_SIZE, INPUT_SIZE):
            raise ValueError(f"NCNN detector expected (1,3,256,256), got {tensor.shape}")
        tensor = np.ascontiguousarray(tensor)
        output = np.empty(OUTPUT_SHAPE, dtype=np.float32)
        code = self._library.stroke_ncnn_infer(
            self._handle,
            tensor.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            3,
            INPUT_SIZE,
            INPUT_SIZE,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            output.size,
        )
        if code != 0:
            raise RuntimeError(f"NCNN inference failed ({code}): {self._last_error(self._handle)}")
        return [output]

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._library.stroke_ncnn_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
