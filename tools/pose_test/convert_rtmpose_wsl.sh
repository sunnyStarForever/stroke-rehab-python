#!/usr/bin/env bash
set -euo pipefail

POSE_TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$POSE_TEST_DIR/../../.." && pwd)"
SOURCE_ONNX="$PROJECT_ROOT/stroke-rehab/including/rtmpose-t/end2end.onnx"
PNNX_PYTHON="${PNNX_PYTHON:-/home/phytium/ncnn_work/.venv-pnnx/bin/python}"
PNNX_BIN="${PNNX_BIN:-/home/phytium/ncnn_work/.venv-pnnx/bin/pnnx}"
WORK_DIR="${RTMPOSE_NCNN_WORK_DIR:-/home/phytium/pose_test/rtmpose_ncnn}"
MODEL_DIR="$POSE_TEST_DIR/models"

test -f "$SOURCE_ONNX"
test -x "$PNNX_BIN"
mkdir -p "$WORK_DIR" "$MODEL_DIR" "$POSE_TEST_DIR/reports"
cp "$SOURCE_ONNX" "$WORK_DIR/rtmpose_halpe26_fp32.onnx"

cd "$WORK_DIR"
"$PNNX_BIN" rtmpose_halpe26_fp32.onnx \
  inputshape=[1,3,256,192]f32 \
  fp16=0 optlevel=2 \
  2>&1 | tee "$MODEL_DIR/conversion.log"

cp rtmpose_halpe26_fp32.ncnn.param "$MODEL_DIR/"
cp rtmpose_halpe26_fp32.ncnn.bin "$MODEL_DIR/"
cp rtmpose_halpe26_fp32_ncnn.py "$MODEL_DIR/"
cp rtmpose_halpe26_fp32.pnnx.param "$MODEL_DIR/"
cp rtmpose_halpe26_fp32.pnnx.bin "$MODEL_DIR/"
cp rtmpose_halpe26_fp32.pnnx.onnx "$MODEL_DIR/"

{
  echo "pnnx=$($PNNX_PYTHON -c 'import importlib.metadata as m; print(m.version("pnnx"))')"
  echo "ncnn_commit=$(git -C /home/phytium/ncnn-20250503 rev-parse HEAD)"
  sha256sum "$SOURCE_ONNX" "$MODEL_DIR"/rtmpose_halpe26_fp32.ncnn.param \
    "$MODEL_DIR"/rtmpose_halpe26_fp32.ncnn.bin
} > "$MODEL_DIR/model_manifest.txt"

echo "Converted model written to $MODEL_DIR"
