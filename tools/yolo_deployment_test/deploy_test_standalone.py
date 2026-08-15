#!/usr/bin/env python3
"""Deployment readiness test — STANDALONE (no project dependency).

Put this script alongside ./models/ and ./test_data/ in a single folder,
then run it anywhere (x86 or ARM).

Expected folder layout:
  test_kit/
  ├── deploy_test_standalone.py    ← this script
  ├── models/                      ← ONNX files to test
  │   ├── distill_v8n_fp32.onnx
  │   ├── distill_v8n_fp16.onnx
  │   ├── distill_v8n_int8.onnx
  │   ├── v8n_fp32.onnx
  │   └── v5n_fp32.onnx
  ├── test_data/                   ← 100 images + labels + dataset.yaml
  │   ├── dataset.yaml
  │   ├── images/val/  (100 jpg)
  │   └── labels/val/  (100 txt)
  └── requirements.txt

Usage:
  pip install -r requirements.txt
  python deploy_test_standalone.py
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

import cv2, numpy as np

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
DATA_DIR = BASE / "test_data"
DATA_YAML = DATA_DIR / "dataset.yaml"
IMGSZ = 256
N_WARMUP = 10
CONF_THRES = 0.25
NMS_THRES = 0.45
MAP_CONF_THRES = 0.001
MAP_NMS_THRES = 0.70
MAX_DET = 300

# ---- model registry (file names inside models/) ----------------------------
MODELS = [
    ("FP32 distill",   MODEL_DIR / "distill_v8n_fp32.onnx"),
    ("FP16 distill",   MODEL_DIR / "distill_v8n_fp16.onnx"),
    ("INT8 distill",   MODEL_DIR / "distill_v8n_int8.onnx"),
    ("FP32 v8n base",  MODEL_DIR / "v8n_fp32.onnx"),
    ("FP32 v5n base",  MODEL_DIR / "v5n_fp32.onnx"),
]


def patch_torch_vital():
    try:
        import torch
        if not hasattr(torch, "set_vital"):
            torch.set_vital = lambda *a, **k: None
    except ImportError:
        pass


def letterbox(img: np.ndarray, size: int = IMGSZ) -> np.ndarray:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dy, dx = (size - nh) // 2, (size - nw) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas


def letterbox_params(img: np.ndarray, size: int = IMGSZ) -> tuple[float, int, int]:
    """Return the scale and padding used by :func:`letterbox`."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    return r, (size - nw) // 2, (size - nh) // 2


def preprocess(img: np.ndarray) -> np.ndarray:
    """Letterbox and convert one BGR image to the model input tensor."""
    canvas = letterbox(img)
    rgb = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(rgb, 0)


def decode_detections(
    outputs: list[np.ndarray],
    img: np.ndarray,
    conf_thres: float = CONF_THRES,
    nms_thres: float = NMS_THRES,
    max_det: int = MAX_DET,
) -> list[tuple[float, float, float, float, float]]:
    """Decode one-class YOLOv8/YOLOv5 output into original-image boxes."""
    pred = np.squeeze(outputs[0])
    if pred.ndim != 2:
        return []
    # Exported YOLOv8 commonly emits (channels, anchors); accept both layouts.
    if pred.shape[0] <= 16 and pred.shape[1] > pred.shape[0]:
        pred = pred.T
    if pred.shape[1] < 5:
        return []
    # YOLOv8 single-class: xywh + class score (5 values).
    # YOLOv5 single-class: xywh + objectness + class score (6 values).
    scores = pred[:, 4] if pred.shape[1] == 5 else pred[:, 4] * pred[:, 5]
    keep = scores >= conf_thres
    boxes = pred[keep, :4]
    scores = scores[keep]
    if not len(boxes):
        return []
    xywh = [[float(x - w / 2), float(y - h / 2), float(w), float(h)]
            for x, y, w, h in boxes]
    indices = cv2.dnn.NMSBoxes(xywh, scores.tolist(), conf_thres, nms_thres)
    if len(indices) == 0:
        return []
    r, dx, dy = letterbox_params(img)
    h, w = img.shape[:2]
    detections = []
    kept_indices = np.asarray(indices).reshape(-1)
    kept_indices = kept_indices[np.argsort(scores[kept_indices])[::-1]][:max_det]
    for index in kept_indices:
        x, y, bw, bh = xywh[int(index)]
        x1 = max(0.0, min(w, (x - dx) / r))
        y1 = max(0.0, min(h, (y - dy) / r))
        x2 = max(0.0, min(w, (x + bw - dx) / r))
        y2 = max(0.0, min(h, (y + bh - dy) / r))
        if x2 > x1 and y2 > y1:
            detections.append((x1, y1, x2, y2, float(scores[int(index)])))
    return detections


def postprocess(outputs: list[np.ndarray], img: np.ndarray) -> int:
    """Run the single-class YOLOv8 decode/filter/NMS path and return detections."""
    return len(decode_detections(outputs, img))


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def read_ground_truth(label_path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5 or parts[0] != "0":
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        boxes.append(((cx - bw / 2) * width, (cy - bh / 2) * height,
                      (cx + bw / 2) * width, (cy + bh / 2) * height))
    return boxes


def validate_map50(label: str, model_path: Path, image_paths: list[Path]) -> dict:
    """Compute one-class, 101-point interpolated AP@0.50."""
    import onnxruntime as ort

    if not model_path.exists():
        return {"label": label, "error": f"file not found: {model_path.name}"}
    sopts = ort.SessionOptions()
    sopts.intra_op_num_threads = 1
    sopts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sopts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    predictions, ground_truth = [], {}
    total_gt = 0
    for image_id, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        label_path = DATA_DIR / "labels" / "val" / f"{image_path.stem}.txt"
        ground_truth[image_id] = read_ground_truth(label_path, w, h)
        total_gt += len(ground_truth[image_id])
        outputs = sess.run(None, {iname: preprocess(image)})
        detections = decode_detections(
            outputs, image, MAP_CONF_THRES, MAP_NMS_THRES, MAX_DET)
        for x1, y1, x2, y2, score in detections:
            predictions.append((score, image_id, (x1, y1, x2, y2)))
    predictions.sort(key=lambda item: item[0], reverse=True)
    if not predictions:
        return {
            "label": label, "images": len(image_paths), "ground_truth": total_gt,
            "predictions": 0, "true_positives": 0, "false_positives": 0,
            "mAP50": 0.0, "recall": 0.0, "precision": 0.0,
            "confidence_threshold": MAP_CONF_THRES,
            "nms_iou_threshold": MAP_NMS_THRES,
            "ap_method": "101-point interpolation",
        }
    matched = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in ground_truth.items()}
    tp, fp = [], []
    for _, image_id, prediction in predictions:
        boxes = ground_truth[image_id]
        best_index, best_iou = -1, 0.0
        for index, target in enumerate(boxes):
            if not matched[image_id][index]:
                iou = box_iou(prediction, target)
                if iou > best_iou:
                    best_iou, best_index = iou, index
        if best_iou >= 0.50:
            matched[image_id][best_index] = True
            tp.append(1.0); fp.append(0.0)
        else:
            tp.append(0.0); fp.append(1.0)
    if not total_gt:
        return {"label": label, "error": "no ground-truth boxes found"}
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / total_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    recall_curve = np.concatenate(([0.0], recall, [1.0]))
    precision_curve = np.concatenate(([1.0], precision, [0.0]))
    precision_curve = np.maximum.accumulate(precision_curve[::-1])[::-1]
    interpolation_points = np.linspace(0.0, 1.0, 101)
    ap50 = float(np.trapz(
        np.interp(interpolation_points, recall_curve, precision_curve),
        interpolation_points))
    return {
        "label": label, "images": len(image_paths), "ground_truth": total_gt,
        "predictions": len(predictions), "true_positives": int(tp[-1]) if len(tp) else 0,
        "false_positives": int(fp[-1]) if len(fp) else 0,
        "mAP50": round(ap50, 4), "recall": round(float(recall[-1]) if len(recall) else 0.0, 4),
        "precision": round(float(precision[-1]) if len(precision) else 0.0, 4),
        "confidence_threshold": MAP_CONF_THRES,
        "nms_iou_threshold": MAP_NMS_THRES,
        "ap_method": "101-point interpolation",
    }


def validate_all_models_map50(image_paths: list[Path]) -> list[dict]:
    """Validate every deployment model and persist one comparable report."""
    results = []
    print(f"\n{'='*88}")
    print(f"  ALL-MODEL mAP50 VALIDATION ({len(image_paths)} labeled images)")
    print(f"{'='*88}")
    for label, model_path in MODELS:
        print(f"  [{label}] {model_path.name} ...", flush=True)
        try:
            result = validate_map50(label, model_path, image_paths)
        except Exception as exc:
            result = {"label": label, "error": repr(exc)}
        results.append(result)
        if result.get("mAP50") is not None:
            print("    mAP50={mAP50:.4f}  precision={precision:.4f}  recall={recall:.4f} "
                  "TP={true_positives} FP={false_positives} GT={ground_truth}".format(**result))
        else:
            print(f"    ERROR: {result.get('error', 'unknown error')}")
    (BASE / "all_models_map50_validation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n  Summary")
    print(f"  {'Model':<20s} {'mAP50':>8s} {'Precision':>10s} {'Recall':>8s} {'Preds':>8s}")
    for result in results:
        if result.get("mAP50") is None:
            print(f"  {result['label']:<20s} {'ERR':>8s}")
            continue
        print(f"  {result['label']:<20s} {result['mAP50']:>8.4f} "
              f"{result['precision']:>10.4f} {result['recall']:>8.4f} "
              f"{result['predictions']:>8d}")
    print("\n  Raw JSON: all_models_map50_validation.json")
    print(f"{'='*88}")
    return results


def benchmark_e2e(label: str, model_path: Path, imgs: list[np.ndarray]) -> dict:
    """Break down real per-frame CPU work: preprocessing, inference and NMS."""
    import onnxruntime as ort

    if not model_path.exists():
        return {"label": label, "error": f"file not found: {model_path.name}"}
    sopts = ort.SessionOptions()
    sopts.intra_op_num_threads = 1
    sopts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sopts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    samples = []
    for index, img in enumerate(imgs):
        t0 = time.perf_counter()
        inp = preprocess(img)
        t1 = time.perf_counter()
        outputs = sess.run(None, {iname: inp})
        t2 = time.perf_counter()
        count = postprocess(outputs, img)
        t3 = time.perf_counter()
        if index >= N_WARMUP:
            samples.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3,
                            (t3 - t2) * 1e3, (t3 - t0) * 1e3, count))
    data = np.asarray(samples, dtype=np.float64)
    return {
        "label": label,
        "frames": int(len(data)),
        "preprocess_ms_mean": round(float(data[:, 0].mean()), 2),
        "inference_ms_mean": round(float(data[:, 1].mean()), 2),
        "postprocess_ms_mean": round(float(data[:, 2].mean()), 2),
        "e2e_ms_mean": round(float(data[:, 3].mean()), 2),
        "e2e_ms_p95": round(float(np.percentile(data[:, 3], 95)), 2),
        "e2e_fps": round(float(1e3 / data[:, 3].mean()), 2),
        "detections_total": int(data[:, 4].sum()),
    }


def test_one(label: str, model_path: Path, imgs: list[np.ndarray]) -> dict:
    """Measure speed + accuracy for one ONNX model."""
    import onnxruntime as ort
    patch_torch_vital()

    if not model_path.exists():
        return {"label": label, "fps": None, "mAP50": None,
                "error": f"file not found: {model_path.name}"}

    # ---- ONNX speed ----
    sopts = ort.SessionOptions()
    sopts.intra_op_num_threads = 1
    sopts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sopts, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    lats = []
    for i, img in enumerate(imgs):
        inp = preprocess(img)
        if i < N_WARMUP:
            sess.run(None, {iname: inp})
            continue
        t0 = time.perf_counter()
        sess.run(None, {iname: inp})
        lats.append((time.perf_counter() - t0) * 1e3)

    mean_ms = float(np.mean(lats))
    p95 = float(np.percentile(lats, 95))

    # ---- mAP via ultralytics ----
    mAP50, mAP95 = None, None
    try:
        from ultralytics import YOLO
        patch_torch_vital()
        m = YOLO(str(model_path))
        r = m.val(data=str(DATA_YAML), imgsz=IMGSZ, batch=32, workers=0,
                  split="val", device="cpu", verbose=False, exist_ok=True,
                  project=str(BASE / "runs"), name=label.replace(" ", "_"), plots=False)
        mAP50 = round(float(r.box.map50), 4)
        mAP95 = round(float(r.box.map), 4)
    except Exception as e:
        pass  # mAP stays None

    return {"label": label, "mean_ms": round(mean_ms, 2),
            "fps": round(1e3 / mean_ms, 2), "p95_ms": p95,
            "mAP50": mAP50, "mAP50_95": mAP95,
            "size_mb": round(model_path.stat().st_size / 1e6, 1)}


def main():
    # Detect platform
    import platform
    plat = platform.machine()
    print(f"Platform: {plat} ({'ARM' if 'aarch' in plat else 'x86'})")
    print(f"Data dir: {DATA_DIR}  ({'EXISTS' if DATA_DIR.exists() else 'MISSING!'})")
    print()

    # Load images
    img_dir = DATA_DIR / "images" / "val"
    if not img_dir.exists():
        print(f"ERROR: {img_dir} not found — please create test_data/images/val/ with 100 jpg files")
        sys.exit(1)
    image_paths = sorted(img_dir.glob("*.jpg"))[:100]
    imgs = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append(img)
    print(f"Loaded {len(imgs)} real images\n")

    if "--map-only" in sys.argv:
        validate_all_models_map50(image_paths)
        return

    # Test all models
    results = []
    for label, path in MODELS:
        print(f"  [{label}] {path.name} ...")
        r = test_one(label, path, imgs)
        results.append(r)
        if r.get("fps"):
            print(f"    speed: {r['fps']:.1f} FPS  mAP50={r.get('mAP50', 'N/A')}")
        else:
            print(f"    SKIP: {r.get('error', 'unknown')}")

    # Summary table
    print(f"\n{'='*72}")
    print(f"  DEPLOYMENT TEST RESULTS ({len(imgs)} real images, {'ARM' if 'aarch' in plat else 'x86'})")
    print(f"{'='*72}")
    print(f"  {'Model':<20s} {'Speed':>10s} {'P95':>8s} {'mAP50':>8s} {'Size':>8s}")
    print(f"  {'':-<20s} {'':->10s} {'':->8s} {'':->8s} {'':->8s}")
    for r in results:
        spd = f"{r['fps']:.1f} FPS" if r.get("fps") else "ERR"
        p95 = f"{r['p95_ms']:.1f}ms" if r.get("p95_ms") else "-"
        m50 = f"{r['mAP50']:.4f}" if r.get("mAP50") is not None else "-"
        sz = f"{r['size_mb']}MB" if r.get("size_mb") else "-"
        print(f"  {r['label']:<20s} {spd:>10s} {p95:>8s} {m50:>8s} {sz:>8s}")

    (BASE / "test_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  Raw JSON: test_results.json")

    # Production candidate: measured as the complete CPU image-to-detection path.
    print("\n  [FP16 distill] end-to-end latency breakdown ...")
    e2e = benchmark_e2e("FP16 distill", MODEL_DIR / "distill_v8n_fp16.onnx", imgs)
    (BASE / "e2e_latency_breakdown.json").write_text(
        json.dumps(e2e, ensure_ascii=False, indent=2), encoding="utf-8")
    if e2e.get("e2e_fps"):
        print("  E2E: preprocess={preprocess_ms_mean:.2f}ms  inference={inference_ms_mean:.2f}ms "
              "postprocess={postprocess_ms_mean:.2f}ms  total={e2e_ms_mean:.2f}ms "
              "P95={e2e_ms_p95:.2f}ms  FPS={e2e_fps:.2f}".format(**e2e))
        print("  Raw E2E JSON: e2e_latency_breakdown.json")
    else:
        print(f"  E2E benchmark failed: {e2e.get('error', 'unknown error')}")

    validate_all_models_map50(image_paths)
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
