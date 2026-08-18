#!/usr/bin/env bash
# Build the Python runtime's NCNN C ABI bridge against the verified PhyGCC NCNN archive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCNN_INCLUDE_DIR="${NCNN_INCLUDE_DIR:-/home/user/ncnn-e2000-fp32/include}"
NCNN_STATIC_LIB="${NCNN_STATIC_LIB:-/home/user/ncnn-20250503/build-e2000-phygcc-fp32/src/libncnn.a}"
OUTPUT="${NCNN_BRIDGE_OUTPUT:-$SCRIPT_DIR/rehab_engine/libstroke_ncnn_detector.so}"
CXX="${CXX:-g++}"

[[ -f "$NCNN_INCLUDE_DIR/ncnn/net.h" ]] || { echo "Missing NCNN headers: $NCNN_INCLUDE_DIR" >&2; exit 1; }
[[ -f "$NCNN_STATIC_LIB" ]] || { echo "Missing PhyGCC NCNN archive: $NCNN_STATIC_LIB" >&2; exit 1; }
mkdir -p "$(dirname "$OUTPUT")"

"$CXX" -O2 -std=c++11 -fPIC -shared \
  -I"$NCNN_INCLUDE_DIR" \
  "$SCRIPT_DIR/native/ncnn_detector_bridge.cpp" \
  "$NCNN_STATIC_LIB" \
  -Wl,--exclude-libs,ALL -fopenmp -pthread -ldl \
  -o "$OUTPUT"

echo "Built $OUTPUT"
file "$OUTPUT"
