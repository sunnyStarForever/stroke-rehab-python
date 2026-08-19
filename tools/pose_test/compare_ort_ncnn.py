"""Run ORT and NCNN on identical Halpe200 tensors and compare SimCC outputs."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import ncnn
import numpy as np
import onnxruntime as ort

from common import CONFIG, ROOT, sha256, write_json


def map_outputs(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    mapped = {int(np.asarray(value).shape[-1]): np.asarray(value) for value in outputs}
    if 384 not in mapped or 512 not in mapped:
        raise RuntimeError(f"Expected SimCC outputs ending in 384 and 512, got {[v.shape for v in outputs]}")
    return mapped[384], mapped[512]


def run_ncnn(net: ncnn.Net, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with net.create_extractor() as extractor:
        if extractor.input("in0", ncnn.Mat(tensor).clone()) != 0:
            raise RuntimeError("NCNN failed to bind in0")
        outputs = []
        for name in ("out0", "out1"):
            code, value = extractor.extract(name)
            if code != 0:
                raise RuntimeError(f"NCNN failed to extract {name}: {code}")
            outputs.append(np.asarray(value, dtype=np.float32)[None])
    return map_outputs(outputs)


def decode(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x2 = np.asarray(x).reshape(26, 384)
    y2 = np.asarray(y).reshape(26, 512)
    x_index = np.argmax(x2, axis=1)
    y_index = np.argmax(y2, axis=1)
    coordinates = np.stack((x_index, y_index), axis=1).astype(np.float32) / float(CONFIG["simcc_split_ratio"])
    confidence = (x2[np.arange(26), x_index] + y2[np.arange(26), y_index]) * 0.5
    return coordinates, confidence


def summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()), "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def main() -> int:
    model_root = ROOT / "models"
    onnx_path = ROOT.parents[2] / "stroke-rehab" / "including" / "rtmpose-t" / "end2end.onnx"
    param_path = model_root / "rtmpose_halpe26_fp32.ncnn.param"
    bin_path = model_root / "rtmpose_halpe26_fp32.ncnn.bin"
    tensor_path = ROOT / "inputs" / "halpe200_nchw_float32.npy"
    metadata = json.loads((ROOT / "inputs" / "metadata.json").read_text(encoding="utf-8"))
    tensors = np.load(tensor_path, mmap_mode="r")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = [item.name for item in session.get_outputs()]
    net = ncnn.Net()
    net.opt.num_threads = 2
    if net.load_param(str(param_path)) != 0 or net.load_model(str(bin_path)) != 0:
        raise RuntimeError("Unable to load NCNN RTMPose")

    samples = []
    raw_mean, raw_max, coordinate_mean, coordinate_max = [], [], [], []
    confidence_mean, valid_delta, ort_ms, ncnn_ms = [], [], [], []
    threshold = float(CONFIG["confidence_threshold"])
    for index, tensor in enumerate(tensors):
        contiguous = np.ascontiguousarray(tensor, dtype=np.float32)
        start = time.perf_counter()
        ort_x, ort_y = map_outputs(session.run(output_names, {input_name: contiguous[None]}))
        ort_ms.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        ncnn_x, ncnn_y = run_ncnn(net, contiguous)
        ncnn_ms.append((time.perf_counter() - start) * 1000.0)
        differences = np.concatenate((np.abs(ort_x - ncnn_x).ravel(), np.abs(ort_y - ncnn_y).ravel()))
        ort_points, ort_conf = decode(ort_x, ort_y)
        ncnn_points, ncnn_conf = decode(ncnn_x, ncnn_y)
        coordinate_difference = np.linalg.norm(ort_points - ncnn_points, axis=1)
        confidence_difference = np.abs(ort_conf - ncnn_conf)
        sample = {
            **metadata[index],
            "raw_abs_mean": float(differences.mean()),
            "raw_abs_max": float(differences.max()),
            "coordinate_px_mean": float(coordinate_difference.mean()),
            "coordinate_px_max": float(coordinate_difference.max()),
            "confidence_abs_mean": float(confidence_difference.mean()),
            "valid_keypoint_delta": int(abs(np.count_nonzero(ort_conf >= threshold) - np.count_nonzero(ncnn_conf >= threshold))),
            "finite": bool(np.isfinite(ncnn_x).all() and np.isfinite(ncnn_y).all()),
        }
        samples.append(sample)
        raw_mean.append(sample["raw_abs_mean"]); raw_max.append(sample["raw_abs_max"])
        coordinate_mean.append(sample["coordinate_px_mean"]); coordinate_max.append(sample["coordinate_px_max"])
        confidence_mean.append(sample["confidence_abs_mean"]); valid_delta.append(sample["valid_keypoint_delta"])

    aggregate = {
        "raw_abs_mean": summary(raw_mean), "raw_abs_max": summary(raw_max),
        "coordinate_px_mean": summary(coordinate_mean), "coordinate_px_max": summary(coordinate_max),
        "confidence_abs_mean": summary(confidence_mean), "valid_keypoint_delta": summary(valid_delta),
        "ort_ms_host": summary(ort_ms[10:]), "ncnn_ms_host": summary(ncnn_ms[10:]),
    }
    passed = bool(
        len(samples) == int(CONFIG["sample_count"])
        and all(item["finite"] for item in samples)
        and aggregate["coordinate_px_mean"]["mean"] <= 1.0
        and aggregate["coordinate_px_mean"]["p95"] <= 2.0
        and aggregate["confidence_abs_mean"]["mean"] <= 0.01
    )
    report = {
        "ok": passed, "instances": len(samples),
        "onnx_sha256": sha256(onnx_path), "ncnn_param_sha256": sha256(param_path),
        "ncnn_bin_sha256": sha256(bin_path), "input_sha256": sha256(tensor_path),
        "output_shapes": {"simcc_x": [1, 26, 384], "simcc_y": [1, 26, 512]},
        "aggregate": aggregate, "samples": samples,
        "note": "Host timing is informational only; board timing is out of scope.",
    }
    report_path = ROOT / "reports" / "ort_ncnn_consistency.json"
    write_json(report_path, report)
    markdown = [
        "# RTMPose ORT / NCNN FP32 一致性报告", "", f"- 结果：{'通过' if passed else '未通过'}",
        f"- 实例数：{len(samples)}", "- 输入：`1×3×256×192`", "- 输出：`1×26×384`、`1×26×512`", "",
        "| 指标 | Mean | P95 | Max |", "|---|---:|---:|---:|",
    ]
    for key in ("raw_abs_mean", "raw_abs_max", "coordinate_px_mean", "coordinate_px_max", "confidence_abs_mean", "valid_keypoint_delta"):
        value = aggregate[key]
        markdown.append(f"| {key} | {value['mean']:.6f} | {value['p95']:.6f} | {value['max']:.6f} |")
    markdown.extend(["", "> 主机耗时仅供检查；飞腾板测速留待下一阶段。", ""])
    (ROOT / "reports" / "ort_ncnn_consistency.md").write_text("\n".join(markdown), encoding="utf-8")
    print(json.dumps({"ok": passed, "instances": len(samples), "aggregate": aggregate}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
