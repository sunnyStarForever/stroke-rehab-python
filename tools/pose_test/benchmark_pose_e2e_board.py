"""End-to-end Halpe200 RTMPose benchmark for ORT and PhyGCC NCNN."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np


INPUT_WIDTH = 192
INPUT_HEIGHT = 256
PADDING = 1.25
MEAN = np.asarray((123.675, 116.28, 103.53), dtype=np.float32)
STD = np.asarray((58.395, 57.12, 57.375), dtype=np.float32)


class NcnnBackend:
    def __init__(self, library: Path, param: Path, binary: Path, threads: int):
        self.lib = ctypes.CDLL(str(library.resolve()))
        self.production_abi = hasattr(self.lib, "stroke_rtmpose_ncnn_create")
        prefix = "stroke_rtmpose_ncnn_" if self.production_abi else "rtmpose_ncnn_"
        self.last_error = getattr(self.lib, prefix + "last_error")
        self.create = getattr(self.lib, prefix + "create")
        self.infer = getattr(self.lib, prefix + "infer")
        self.destroy = getattr(self.lib, prefix + "destroy")
        self.last_error.restype = ctypes.c_char_p
        self.create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.create.restype = ctypes.c_void_p
        production_args = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        legacy_args = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_float)] * 3
        self.infer.argtypes = production_args if self.production_abi else legacy_args
        self.infer.restype = ctypes.c_int
        self.destroy.argtypes = [ctypes.c_void_p]
        self.handle = self.create(
            os.fsencode(param), os.fsencode(binary), threads
        )
        if not self.handle:
            raise RuntimeError(self._error())
        self.x = np.empty((1, 26, 384), dtype=np.float32)
        self.y = np.empty((1, 26, 512), dtype=np.float32)

    def _error(self) -> str:
        value = self.last_error(self.handle) if self.production_abi else self.last_error()
        return value.decode("utf-8", errors="replace") if value else "unknown NCNN error"

    def run(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value = np.ascontiguousarray(tensor, dtype=np.float32)
        pointers = (
            value.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if self.production_abi:
            code = self.infer(
                self.handle, pointers[0], 3, 256, 192,
                pointers[1], self.x.size, pointers[2], self.y.size,
            )
        else:
            code = self.infer(self.handle, *pointers)
        if code != 0:
            raise RuntimeError(f"NCNN inference failed ({code}): {self._error()}")
        return self.x, self.y

    def close(self) -> None:
        if self.handle:
            self.destroy(self.handle)
            self.handle = None


class OrtBackend:
    def __init__(self, model: Path, threads: int):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.version = ort.__version__
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def run(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        outputs = self.session.run(["simcc_x", "simcc_y"], {"input": tensor})
        return np.asarray(outputs[0]), np.asarray(outputs[1])

    def close(self) -> None:
        pass


def third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = a - b
    return b + np.asarray((-direction[1], direction[0]), dtype=np.float32)


def preprocess(image: np.ndarray, bbox: list[float]) -> tuple[np.ndarray, np.ndarray]:
    image_h, image_w = image.shape[:2]
    x = float(np.clip(bbox[0], 0, image_w - 1))
    y = float(np.clip(bbox[1], 0, image_h - 1))
    width = min(max(1.0, float(bbox[2])), image_w - x)
    height = min(max(1.0, float(bbox[3])), image_h - y)
    aspect = INPUT_WIDTH / INPUT_HEIGHT
    center = np.asarray((x + width * 0.5, y + height * 0.5), dtype=np.float32)
    if width > aspect * height:
        height = width / aspect
    else:
        width = height * aspect
    width *= PADDING
    height *= PADDING
    source_direction = np.asarray((0.0, -0.5 * width), dtype=np.float32)
    target_center = np.asarray((INPUT_WIDTH * 0.5, INPUT_HEIGHT * 0.5), dtype=np.float32)
    target_direction = np.asarray((0.0, -0.5 * INPUT_WIDTH), dtype=np.float32)
    source = np.stack((center, center + source_direction, third_point(center, center + source_direction)))
    target = np.stack((target_center, target_center + target_direction,
                       third_point(target_center, target_center + target_direction)))
    affine = cv2.getAffineTransform(source.astype(np.float32), target.astype(np.float32))
    warped = cv2.warpAffine(
        image, affine, (INPUT_WIDTH, INPUT_HEIGHT), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    ).astype(np.float32)
    inverse = cv2.invertAffineTransform(affine).astype(np.float32)
    warped = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
    tensor = ((warped - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    return np.ascontiguousarray(tensor), inverse


def decode(x: np.ndarray, y: np.ndarray, inverse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x2 = np.asarray(x).reshape(26, 384)
    y2 = np.asarray(y).reshape(26, 512)
    x_index = np.argmax(x2, axis=1)
    y_index = np.argmax(y2, axis=1)
    px = x_index.astype(np.float32) / 2.0
    py = y_index.astype(np.float32) / 2.0
    points = np.empty((26, 2), dtype=np.float32)
    points[:, 0] = inverse[0, 0] * px + inverse[0, 1] * py + inverse[0, 2]
    points[:, 1] = inverse[1, 0] * px + inverse[1, 1] * py + inverse[1, 2]
    scores = (x2[np.arange(26), x_index] + y2[np.arange(26), y_index]) * 0.5
    return points, scores


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("ort", "ncnn"), required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--param", type=Path)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    expected_affinity = {2, 3}
    actual_affinity = set(os.sched_getaffinity(0))
    if actual_affinity != expected_affinity:
        raise RuntimeError(f"CPU affinity must be [2, 3], got {sorted(actual_affinity)}")
    cv2.setNumThreads(1)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    if len(metadata) != 200:
        raise RuntimeError(f"Expected 200 Halpe instances, got {len(metadata)}")
    if args.backend == "ort":
        if not args.onnx:
            parser.error("--onnx is required for ORT")
        backend = OrtBackend(args.onnx, args.threads)
        engine = "onnxruntime-cpu"
    else:
        if not args.param or not args.bin or not args.library:
            parser.error("--param, --bin and --library are required for NCNN")
        backend = NcnnBackend(args.library, args.param, args.bin, args.threads)
        engine = "ncnn-phygcc-fp32-ctypes"

    def run_one(item: dict, collect: bool) -> tuple[dict[str, float], float]:
        total_start = time.perf_counter_ns()
        start = total_start
        image = cv2.imread(str(args.images / item["file_name"]), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unable to read {item['file_name']}")
        decode_image_ms = (time.perf_counter_ns() - start) / 1_000_000.0
        start = time.perf_counter_ns()
        tensor, inverse = preprocess(image, item["bbox"])
        preprocess_ms = (time.perf_counter_ns() - start) / 1_000_000.0
        start = time.perf_counter_ns()
        simcc_x, simcc_y = backend.run(tensor)
        inference_ms = (time.perf_counter_ns() - start) / 1_000_000.0
        start = time.perf_counter_ns()
        points, scores = decode(simcc_x, simcc_y, inverse)
        if not np.isfinite(simcc_x).all() or not np.isfinite(simcc_y).all():
            raise RuntimeError("Backend produced non-finite SimCC output")
        postprocess_ms = (time.perf_counter_ns() - start) / 1_000_000.0
        total_ms = (time.perf_counter_ns() - total_start) / 1_000_000.0
        checksum = float(points.sum() + scores.sum())
        stages = {
            "image_decode": decode_image_ms,
            "preprocess": preprocess_ms,
            "inference": inference_ms,
            "postprocess": postprocess_ms,
            "e2e": total_ms,
        }
        return stages if collect else {}, checksum

    try:
        for index in range(args.warmup):
            run_one(metadata[index % len(metadata)], False)
        timings = {key: [] for key in ("image_decode", "preprocess", "inference", "postprocess", "e2e")}
        checksum = 0.0
        for _ in range(args.repeat):
            for item in metadata:
                stages, value = run_one(item, True)
                checksum += value
                for key, stage_ms in stages.items():
                    timings[key].append(stage_ms)
    finally:
        backend.close()

    result = {
        "engine": engine,
        "dataset": "Halpe200-val-body26",
        "samples": len(metadata),
        "repeat": args.repeat,
        "measurements": len(timings["e2e"]),
        "warmup": args.warmup,
        "threads": args.threads,
        "cpu_affinity": sorted(actual_affinity),
        "input_shape": [1, 3, 256, 192],
        "timing": {key: summarize(value) for key, value in timings.items()},
        "e2e_fps": 1000.0 / statistics.fmean(timings["e2e"]),
        "checksum": checksum,
        "opencv_version": cv2.__version__,
        "platform": platform.platform(),
        "scope": "JPEG decode + bbox affine/normalize + inference + SimCC decode/inverse affine; warm page cache",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
