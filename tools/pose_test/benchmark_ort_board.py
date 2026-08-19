"""Benchmark RTMPose ONNX Runtime on the prepared Halpe200 tensors."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ort_board_benchmark.json"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    expected_affinity = {2, 3}
    if hasattr(os, "sched_getaffinity"):
        actual_affinity = set(os.sched_getaffinity(0))
        if actual_affinity != expected_affinity:
            raise RuntimeError(f"CPU affinity must be {sorted(expected_affinity)}, got {sorted(actual_affinity)}")
    else:
        actual_affinity = set()

    tensors = np.load(args.input, mmap_mode="r")
    if tensors.shape != (200, 3, 256, 192) or tensors.dtype != np.float32:
        raise RuntimeError(f"Expected float32 (200,3,256,192), got {tensors.dtype} {tensors.shape}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = [item.name for item in session.get_outputs()]

    for i in range(args.warmup):
        session.run(output_names, {input_name: np.ascontiguousarray(tensors[i % len(tensors)][None])})

    latencies: list[float] = []
    checksum = 0.0
    for _ in range(args.repeat):
        for tensor in tensors:
            value = np.ascontiguousarray(tensor[None])
            start = time.perf_counter_ns()
            outputs = session.run(output_names, {input_name: value})
            latencies.append((time.perf_counter_ns() - start) / 1_000_000.0)
            checksum += sum(float(np.asarray(output).reshape(-1)[0]) for output in outputs)

    result = {
        "engine": "onnxruntime-cpu",
        "model": str(args.model),
        "input": str(args.input),
        "input_shape": list(tensors.shape[1:]),
        "samples": len(tensors),
        "repeat": args.repeat,
        "measurements": len(latencies),
        "warmup": args.warmup,
        "threads": args.threads,
        "cpu_affinity": sorted(actual_affinity),
        "mean_ms": statistics.fmean(latencies),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "fps": 1000.0 / statistics.fmean(latencies),
        "checksum": checksum,
        "onnxruntime_version": ort.__version__,
        "platform": platform.platform(),
        "scope": "model inference only; preprocessed NCHW input; model load excluded",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
