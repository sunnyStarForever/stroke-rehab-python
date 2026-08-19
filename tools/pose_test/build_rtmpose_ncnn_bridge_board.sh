#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCNN_INCLUDE_DIR="${NCNN_INCLUDE_DIR:-/home/user/ncnn-e2000-fp32/include}"
NCNN_STATIC_LIB="${NCNN_STATIC_LIB:-/home/user/ncnn-20250503/build-e2000-phygcc-fp32/src/libncnn.a}"
CXX="${CXX:-g++}"
OUTPUT="${OUTPUT:-$SCRIPT_DIR/librtmpose_ncnn_phygcc.so}"

[[ -f "$NCNN_INCLUDE_DIR/ncnn/net.h" ]] || { echo "Missing header: $NCNN_INCLUDE_DIR/ncnn/net.h" >&2; exit 1; }
[[ -f "$NCNN_STATIC_LIB" ]] || { echo "Missing archive: $NCNN_STATIC_LIB" >&2; exit 1; }

"$CXX" -O3 -DNDEBUG -std=c++11 -fPIC -shared \
  -I"$NCNN_INCLUDE_DIR" \
  "$SCRIPT_DIR/rtmpose_ncnn_bridge.cpp" \
  "$NCNN_STATIC_LIB" \
  -Wl,--exclude-libs,ALL -fopenmp -pthread -ldl \
  -o "$OUTPUT"

echo "Built $OUTPUT"
file "$OUTPUT"
