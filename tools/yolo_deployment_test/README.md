# YOLO Person Detection Deployment Test Kit

This kit lets you test a distilled YOLOv8n model across FP32/FP16/INT8 variants using 100 real COCO images on your own machine (x86 or ARM Linux).

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the test
python deploy_test_standalone.py

# 3. Results in test_results.json + printed table on screen
```

## What's Inside

```
test_kit/
├── deploy_test_standalone.py    ← Main test script (self-contained)
├── requirements.txt             ← pip dependencies
├── models/                      ← 5 ONNX models (~40MB total)
│   ├── distill_v8n_fp32.onnx    Best accuracy (mAP50 0.583), 12MB
│   ├── distill_v8n_fp16.onnx    Recommended for ARM (FP16 NEON), 6.5MB
│   ├── distill_v8n_int8.onnx    Smallest (3.5MB) but x86 accuracy collapsed
│   ├── v8n_fp32.onnx            Baseline without distillation
│   └── v5n_fp32.onnx            Lightweight baseline
├── test_data/
│   ├── dataset.yaml             Dataset config (person single class)
│   ├── images/val/              100 real COCO person images
│   └── labels/val/              100 YOLO-format label files
└── README.md
```

## Expected Results (x86 desktop baseline)

| Model | FPS (x86) | mAP50 | Notes |
|-------|----------|-------|-------|
| FP16 distill | ~125 | 0.583 | **Best**: fast + accurate |
| FP32 distill | ~71 | 0.583 | Gold baseline |
| INT8 distill | ~97 | 0.000 | Accuracy collapsed on x86 (may differ on ARM NCNN) |
| FP32 v8n | ~49 | 0.566 | Without distillation |
| FP32 v5n | ~60 | 0.555 | Lightest v5 model |

## On ARM (Phytium Pi etc.)

1. Copy this entire `test_kit/` folder to the ARM board
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `python deploy_test_standalone.py`
4. Compare the ARM results with the x86 baseline above

**ARM Prediction**: FP16 should reach 15-25 FPS (ARM NEON FP16 acceleration that x86 lacks).