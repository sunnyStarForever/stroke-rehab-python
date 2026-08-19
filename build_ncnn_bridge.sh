#!/usr/bin/env bash
# Build the Python runtime's NCNN C ABI bridge against the verified PhyGCC NCNN archive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCNN_INCLUDE_DIR="${NCNN_INCLUDE_DIR:-/home/user/ncnn-e2000-fp32/include}"
NCNN_STATIC_LIB="${NCNN_STATIC_LIB:-/home/user/ncnn-20250503/build-e2000-phygcc-fp32/src/libncnn.a}"
DETECTOR_OUTPUT="${NCNN_BRIDGE_OUTPUT:-$SCRIPT_DIR/rehab_engine/libstroke_ncnn_detector.so}"
POSE_OUTPUT="${RTMPOSE_NCNN_BRIDGE_OUTPUT:-$SCRIPT_DIR/rehab_engine/libstroke_rtmpose_ncnn.so}"
PHYGCC_CXX="/home/user/toolchains/phygcc-10.3.1-20230508-aarch64-linux/bin/g++"
CXX="${CXX:-$PHYGCC_CXX}"

[[ -f "$NCNN_INCLUDE_DIR/ncnn/net.h" ]] || { echo "Missing NCNN headers: $NCNN_INCLUDE_DIR" >&2; exit 1; }
[[ -f "$NCNN_STATIC_LIB" ]] || { echo "Missing PhyGCC NCNN archive: $NCNN_STATIC_LIB" >&2; exit 1; }
[[ -x "$CXX" ]] || { echo "Missing PhyGCC C++ compiler: $CXX" >&2; exit 1; }
mkdir -p "$(dirname "$DETECTOR_OUTPUT")" "$(dirname "$POSE_OUTPUT")"

build_bridge() {
  local source="$1"
  local output="$2"
  "$CXX" -O3 -DNDEBUG -std=c++11 -fPIC -shared \
    -I"$NCNN_INCLUDE_DIR" \
    "$source" \
    "$NCNN_STATIC_LIB" \
    -Wl,--exclude-libs,ALL -fopenmp -pthread -ldl \
    -o "$output"
  echo "Built $output"
  file "$output"
}

build_bridge "$SCRIPT_DIR/native/ncnn_detector_bridge.cpp" "$DETECTOR_OUTPUT"
build_bridge "$SCRIPT_DIR/native/rtmpose_ncnn_bridge.cpp" "$POSE_OUTPUT"
