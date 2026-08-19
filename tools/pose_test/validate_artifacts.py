"""Offline integrity gate for the completed Halpe200/RTMPose NCNN artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import CONFIG, ROOT, sha256, write_json


def main() -> int:
    dataset_root = ROOT / "data" / "halpe200"
    dataset = json.loads((dataset_root / "annotations_halpe26.json").read_text(encoding="utf-8"))
    selection = json.loads((dataset_root / "selected_instances.json").read_text(encoding="utf-8"))
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    integrity = json.loads((ROOT / "reports" / "integrity_report.json").read_text(encoding="utf-8"))
    consistency = json.loads((ROOT / "reports" / "ort_ncnn_consistency.json").read_text(encoding="utf-8"))
    tensors = np.load(ROOT / "inputs" / "halpe200_nchw_float32.npy", mmap_mode="r")
    annotation_ids = [int(item["id"]) for item in dataset["annotations"]]
    selected_ids = [int(item["annotation_id"]) for item in selection["instances"]]
    errors = []

    expected = int(CONFIG["sample_count"])
    if len(dataset["annotations"]) != expected or len(selection["instances"]) != expected:
        errors.append("instance count is not 200")
    if annotation_ids != sorted(annotation_ids) or annotation_ids != selected_ids:
        errors.append("annotation IDs are not deterministic and aligned")
    if len(set(annotation_ids)) != expected:
        errors.append("annotation IDs are not unique")
    if any(len(item.get("keypoints", [])) != 78 for item in dataset["annotations"]):
        errors.append("a Halpe26 annotation does not contain 78 values")
    for item in manifest["images"]:
        path = dataset_root / "images" / item["file_name"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            errors.append(f"missing or changed image: {item['file_name']}")
    if tensors.shape != (expected, 3, 256, 192) or tensors.dtype != np.float32:
        errors.append(f"invalid tensor array: {tensors.shape} {tensors.dtype}")
    if not integrity.get("ok") or not consistency.get("ok"):
        errors.append("integrity or ORT/NCNN consistency gate did not pass")
    for path in (
        ROOT / "models" / "rtmpose_halpe26_fp32.ncnn.param",
        ROOT / "models" / "rtmpose_halpe26_fp32.ncnn.bin",
        ROOT / "models" / "model_manifest.txt",
    ):
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing model artifact: {path.name}")

    report = {
        "ok": not errors,
        "instances": len(annotation_ids),
        "unique_images": len(manifest["images"]),
        "selection_sha256": sha256(dataset_root / "selected_instances.json"),
        "tensor_sha256": sha256(ROOT / "inputs" / "halpe200_nchw_float32.npy"),
        "ncnn_param_sha256": sha256(ROOT / "models" / "rtmpose_halpe26_fp32.ncnn.param"),
        "ncnn_bin_sha256": sha256(ROOT / "models" / "rtmpose_halpe26_fp32.ncnn.bin"),
        "errors": errors,
    }
    write_json(ROOT / "reports" / "final_validation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
