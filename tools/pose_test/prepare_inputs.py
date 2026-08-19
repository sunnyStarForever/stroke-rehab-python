"""Validate Halpe200 and generate production-identical pose input tensors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from common import CONFIG, ROOT, sha256, write_json

PYTHON_ROOT = ROOT.parents[1]
sys.path.insert(0, str(PYTHON_ROOT))
from rehab_engine import PoseConfig  # noqa: E402
from rehab_engine.inference import BoundingBox2D, RtmposeEstimator  # noqa: E402


def main() -> int:
    dataset_root = ROOT / "data" / "halpe200"
    dataset = json.loads((dataset_root / "annotations_halpe26.json").read_text(encoding="utf-8"))
    images = {int(item["id"]): item for item in dataset["images"]}
    annotations = sorted(dataset["annotations"], key=lambda item: int(item["id"]))
    errors = []
    tensors = np.empty((len(annotations), 3, 256, 192), dtype=np.float32)
    inverses = np.empty((len(annotations), 2, 3), dtype=np.float32)
    metadata = []
    estimator = RtmposeEstimator(PoseConfig())
    estimator._load_runtime_params(
        str(PYTHON_ROOT.parent / "stroke-rehab" / "including" / "rtmpose-t" / "pipeline.json"),
        str(PYTHON_ROOT.parent / "stroke-rehab" / "including" / "rtmpose-t" / "detail.json"),
    )
    if (estimator.params.input_width, estimator.params.input_height) != (192, 256):
        raise RuntimeError(f"Unexpected pose input size: {estimator.params}")

    for index, annotation in enumerate(annotations):
        image_info = images[int(annotation["image_id"])]
        image_path = dataset_root / "images" / image_info["file_name"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            errors.append(f"missing/unreadable image: {image_path}")
            continue
        points = annotation.get("keypoints", [])
        if len(points) != 78:
            errors.append(f"annotation {annotation['id']} has {len(points)} keypoint values")
            continue
        x, y, width, height = map(float, annotation["bbox"])
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > image.shape[1] + 1 or y + height > image.shape[0] + 1:
            errors.append(f"annotation {annotation['id']} bbox outside image")
            continue
        tensor, inverse = estimator.preprocess(
            image, BoundingBox2D(x, y, width, height, 1.0, True)
        )
        if tensor.shape != (1, 3, 256, 192) or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
            errors.append(f"annotation {annotation['id']} produced invalid tensor")
            continue
        tensors[index] = tensor[0]
        inverses[index] = inverse
        metadata.append({
            "index": index, "annotation_id": int(annotation["id"]),
            "image_id": int(annotation["image_id"]), "file_name": image_info["file_name"],
            "bbox": [x, y, width, height],
        })

    if errors or len(metadata) != int(CONFIG["sample_count"]):
        write_json(ROOT / "reports" / "integrity_report.json", {
            "ok": False, "errors": errors, "processed": len(metadata)
        })
        raise RuntimeError(f"Halpe200 integrity failed: {errors[:5]}")

    input_root = ROOT / "inputs"
    input_root.mkdir(parents=True, exist_ok=True)
    tensor_path = input_root / "halpe200_nchw_float32.npy"
    inverse_path = input_root / "halpe200_inverse_affine.npy"
    metadata_path = input_root / "metadata.json"
    np.save(tensor_path, tensors)
    np.save(inverse_path, inverses)
    write_json(metadata_path, metadata)
    report = {
        "ok": True, "instances": len(metadata), "tensor_shape": list(tensors.shape),
        "tensor_dtype": str(tensors.dtype), "finite": bool(np.isfinite(tensors).all()),
        "tensor_sha256": sha256(tensor_path), "inverse_sha256": sha256(inverse_path),
        "metadata_sha256": sha256(metadata_path), "errors": [],
    }
    write_json(ROOT / "reports" / "integrity_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
