#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build_rk3576"
ZIG="${ZIG:-/opt/homebrew/bin/zig}"

mkdir -p "${OUT_DIR}"

COMMON_FLAGS=(
  -target aarch64-linux-gnu.2.38
  -std=c++17
  -O3
  -Wall -Wextra
  -I"${SCRIPT_DIR}/include"
  -I"${SCRIPT_DIR}/third_party/rknn"
  -I"${SCRIPT_DIR}/third_party/librga"
)

echo "[1/2] Cross-compiling lighttrack_rk3576 (aarch64-linux-gnu.2.38)..."
"${ZIG}" c++ "${COMMON_FLAGS[@]}" \
  "${SCRIPT_DIR}/src/rga_ops.cpp" \
  "${SCRIPT_DIR}/src/lighttrack_rknn.cpp" \
  "${SCRIPT_DIR}/src/frame_source.cpp" \
  "${SCRIPT_DIR}/src/mjpeg_server.cpp" \
  "${SCRIPT_DIR}/src/mavlink_uart.cpp" \
  "${SCRIPT_DIR}/src/flight_controller.cpp" \
  "${SCRIPT_DIR}/src/main.cpp" \
  -L"${SCRIPT_DIR}/sysroot/lib" \
  -lrknnrt -lrga -lpthread -ldl -lm \
  -Wl,-rpath,/usr/lib -Wl,--strip-debug \
  -o "${OUT_DIR}/lighttrack_rk3576"

echo "[2/2] Cross-compiling test_tracker_policies (aarch64-linux-gnu.2.38)..."
"${ZIG}" c++ "${COMMON_FLAGS[@]}" -UNDEBUG \
  "${SCRIPT_DIR}/src/rga_ops.cpp" \
  "${SCRIPT_DIR}/src/mavlink_uart.cpp" \
  "${SCRIPT_DIR}/src/flight_controller.cpp" \
  "${SCRIPT_DIR}/tests/test_tracker_policies.cpp" \
  -L"${SCRIPT_DIR}/sysroot/lib" \
  -lrga -lpthread -lm \
  -Wl,-rpath,/usr/lib -Wl,--strip-debug \
  -o "${OUT_DIR}/test_tracker_policies"

ls -lh "${OUT_DIR}/lighttrack_rk3576" "${OUT_DIR}/test_tracker_policies"
file "${OUT_DIR}/lighttrack_rk3576"
