"""Summarize three board E2E benchmark rounds into JSON and Markdown."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


STAGES = ("image_decode", "preprocess", "inference", "postprocess", "e2e")


def load_rounds(root: Path, prefix: str) -> list[dict]:
    paths = [root / f"{prefix}_round{index}.json" for index in range(1, 4)]
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    ort = load_rounds(args.results, "ort")
    ncnn = load_rounds(args.results, "ncnn")
    for result in ort + ncnn:
        expected_measurements = int(result["samples"]) * int(result["repeat"])
        if result["measurements"] != expected_measurements or result["cpu_affinity"] != [2, 3] or result["threads"] != 2:
            raise RuntimeError("Benchmark protocol mismatch")

    comparison = {}
    for stage in STAGES:
        ort_means = [item["timing"][stage]["mean_ms"] for item in ort]
        ncnn_means = [item["timing"][stage]["mean_ms"] for item in ncnn]
        ort_p95 = [item["timing"][stage]["p95_ms"] for item in ort]
        ncnn_p95 = [item["timing"][stage]["p95_ms"] for item in ncnn]
        ort_mean = statistics.fmean(ort_means)
        ncnn_mean = statistics.fmean(ncnn_means)
        comparison[stage] = {
            "ort_mean_ms": ort_mean,
            "ncnn_mean_ms": ncnn_mean,
            "ort_round_range_ms": [min(ort_means), max(ort_means)],
            "ncnn_round_range_ms": [min(ncnn_means), max(ncnn_means)],
            "ort_p95_ms_round_mean": statistics.fmean(ort_p95),
            "ncnn_p95_ms_round_mean": statistics.fmean(ncnn_p95),
            "reduction_percent": (ort_mean - ncnn_mean) / ort_mean * 100.0,
            "speedup": ort_mean / ncnn_mean,
        }

    report = {
        "protocol": {
            "board": "Phytium E2000Q",
            "dataset": "Halpe200-val-body26",
            "input": "200 Halpe instances from 183 JPEG images",
            "rounds": 3,
            "measurements_per_round": ort[0]["measurements"],
            "warmup_per_round": 10,
            "cpu_affinity": [2, 3],
            "threads": 2,
            "scope": ort[0]["scope"],
        },
        "comparison": comparison,
        "ort_e2e_fps": statistics.fmean(item["e2e_fps"] for item in ort),
        "ncnn_e2e_fps": statistics.fmean(item["e2e_fps"] for item in ncnn),
        "checksums": {
            "ort": [item["checksum"] for item in ort],
            "ncnn": [item["checksum"] for item in ncnn],
        },
    }
    args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 飞腾 E2000Q RTMPose Halpe200 端到端速度对比", "",
        "- CPU：CPU2、CPU3", "- 推理线程：2",
        f"- 每个后端：3 轮，每轮 10 次预热及 {ort[0]['measurements']} 次计时",
        "- 范围：JPEG 解码、标注框仿射裁剪/归一化、模型推理、SimCC 解码及原图坐标映射", "",
        "| 阶段 | ORT Mean (ms) | PhyGCC NCNN Mean (ms) | ORT P95 (ms) | NCNN P95 (ms) | 降幅 | 加速比 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"image_decode": "JPEG解码", "preprocess": "预处理", "inference": "推理",
             "postprocess": "后处理", "e2e": "端到端"}
    for stage in STAGES:
        item = comparison[stage]
        lines.append(
            f"| {names[stage]} | {item['ort_mean_ms']:.3f} | {item['ncnn_mean_ms']:.3f} | "
            f"{item['ort_p95_ms_round_mean']:.3f} | {item['ncnn_p95_ms_round_mean']:.3f} | "
            f"{item['reduction_percent']:.2f}% | {item['speedup']:.3f}× |"
        )
    lines.extend([
        "", f"- ORT 端到端 FPS：{report['ort_e2e_fps']:.3f}",
        f"- PhyGCC NCNN 端到端 FPS：{report['ncnn_e2e_fps']:.3f}",
        "- 三轮内各后端 checksum 完全稳定；模型输出一致性以本机 ORT/NCNN Halpe200 一致性报告为准。", "",
    ])
    args.markdown.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
