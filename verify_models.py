"""Load the configured production detector and RTMPose backend for one smoke test."""

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

from rehab_engine import load_pipeline_config
from rehab_engine.inference import BoundingBox2D, PersonDetector, RtmposeEstimator
from rehab_engine.ncnn_runtime import OUTPUT_SHAPE, apply_inference_affinity


def _stroke_root(root: Path) -> Path:
    configured = Path(os.environ.get("STROKE_REHAB_ROOT", root.parent)).expanduser()
    candidates = (configured / "stroke-rehab", configured, root)
    return next((path.resolve() for path in candidates if (path / "including").is_dir()), root)


def main() -> int:
    root = Path(__file__).resolve().parent
    stroke_root = _stroke_root(root)
    pose_root = stroke_root / "including" / "rtmpose-t"
    pose_path = pose_root / "end2end.onnx"
    config = load_pipeline_config()

    affinity = apply_inference_affinity(
        getattr(config.pose, "inference_cpu_affinity", (2, 3)),
        bool(getattr(config.pose, "strict_inference_affinity", True)),
    ) if platform.system() == "Linux" else {
        "requested": [2, 3], "effective": None, "verified": False
    }

    detector = PersonDetector(config.pose)
    pose = RtmposeEstimator(config.pose)
    detector_ok = detector.initialize("")
    pose_ok = pose.initialize(
        str(pose_path), str(pose_root / "pipeline.json"), str(pose_root / "detail.json")
    )
    if not detector_ok or not pose_ok:
        print(json.dumps({
            "ok": False,
            "detector_loaded": detector_ok,
            "detector_runtime": detector.runtime_info,
            "pose_loaded": pose_ok,
            "pose_path": str(pose_path),
            "pose_runtime": pose.runtime_info,
            "affinity": affinity,
        }, ensure_ascii=False, indent=2))
        pose.close()
        detector.close()
        return 1

    tensor = np.zeros((1, 3, 256, 256), dtype=np.float32)
    raw = detector.session.run([detector.output_name], {detector.input_name: tensor})[0]
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[80:440, 230:410] = 180
    detected = detector.detect_largest(image)
    roi = detected if detected.valid else BoundingBox2D(0, 0, 640, 480, 1.0, True)
    result = pose.infer(image, roi)
    report = {
        "pose_backend_requested": config.pose.pose_backend,
        "ok": bool(
            result.model_loaded
            and len(result.keypoints) == 26
            and tuple(raw.shape) == OUTPUT_SHAPE
            and detector.runtime_info.get("threads") == 2
            and (
                pose.runtime_info.get("threads") == 2
                if config.pose.pose_backend == "ncnn" else True
            )
            and affinity.get("verified")
        ),
        "detector_loaded": detector_ok,
        "detector_runtime": detector.runtime_info,
        "detector_output_shape": list(raw.shape),
        "pose_loaded": pose_ok,
        "pose_runtime": pose.runtime_info,
        "pose_provider": pose.session.get_providers(),
        "affinity": affinity,
        "person_detected_on_synthetic_frame": detected.valid,
        "pose_valid_keypoints": result.valid_count,
        "pose_mean_score": result.mean_score,
        "pose_ms": result.pose_ms,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    exit_code = 0 if report["ok"] else 1
    pose.close()
    detector.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
