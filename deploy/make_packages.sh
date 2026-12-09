#!/usr/bin/env bash
# Builds two self-contained, ready-to-upload release packages under dist/:
#   1. dist/khadas-rk3588-pn-lighttrack.tar.gz  (Python + RGA + INT8 RKNN + PN + EKF)
#   2. dist/rk3576-cpp-pn-lighttrack.tar.gz     (C++17 ARM64 binary + INT8 RKNN + PN + EKF)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="${ROOT}/dist"
STAGE="$(mktemp -d /tmp/pn_pkg_stage.XXXXXX)"
trap 'rm -rf "${STAGE}"' EXIT

mkdir -p "${DIST}"

# ------------------------------------------------------------------------------
# 1. Khadas RK3588 standalone package
# ------------------------------------------------------------------------------
KH="${STAGE}/khadas-rk3588"
mkdir -p "${KH}/models/rk3588" "${KH}/docs"

cp -R "${ROOT}/lighttrack_control" "${KH}/"
cp -R "${ROOT}/configs" "${KH}/"
cp -R "${ROOT}/tools" "${KH}/"
cp -R "${ROOT}/tests" "${KH}/"
cp "${ROOT}/pyproject.toml" "${ROOT}/README.md" "${KH}/"
cp "${ROOT}/docs/ARCHITECTURE.md" "${KH}/docs/"
cp "${ROOT}/cpp/models/rk3588/lighttrack_init_rk3588_int8.rknn" "${KH}/models/rk3588/"
cp "${ROOT}/cpp/models/rk3588/lighttrack_update_rk3588_256_int8.rknn" "${KH}/models/rk3588/"

# Strip any Python bytecode caches from staged copy
find "${KH}" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "${KH}" -type f -name "*.pyc" -delete 2>/dev/null || true

cat > "${KH}/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${TARGET_DIR:-/home/khadas/PN}"
PYTHON_BIN="${PYTHON_BIN:-}"

if [ -z "${PYTHON_BIN}" ]; then
  if [ -x "/home/khadas/Desktop/stream_lighttrack_old/.venv/bin/python3" ]; then
    PYTHON_BIN="/home/khadas/Desktop/stream_lighttrack_old/.venv/bin/python3"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

echo "[1/5] Installing Khadas RK3588 PN + LightTrack INT8 into ${TARGET_DIR}..."
mkdir -p "${TARGET_DIR}/models/rk3588" "${TARGET_DIR}/configs" "${TARGET_DIR}/docs"

# Preserve existing board-calibrated camera.yaml if present
HAS_CAL=0
if [ -f "${TARGET_DIR}/configs/camera.yaml" ]; then
  cp "${TARGET_DIR}/configs/camera.yaml" /tmp/camera.yaml.bak
  HAS_CAL=1
fi

cp -R "${SRC_DIR}/lighttrack_control" "${TARGET_DIR}/"
cp -R "${SRC_DIR}/tools" "${TARGET_DIR}/"
cp -R "${SRC_DIR}/tests" "${TARGET_DIR}/"
cp -R "${SRC_DIR}/configs/"* "${TARGET_DIR}/configs/"
cp "${SRC_DIR}/models/rk3588/"*.rknn "${TARGET_DIR}/models/rk3588/"
cp "${SRC_DIR}/pyproject.toml" "${SRC_DIR}/README.md" "${TARGET_DIR}/"
cp "${SRC_DIR}/docs/ARCHITECTURE.md" "${TARGET_DIR}/docs/"

if [ "${HAS_CAL}" -eq 1 ]; then
  cp /tmp/camera.yaml.bak "${TARGET_DIR}/configs/camera.yaml"
  rm -f /tmp/camera.yaml.bak
  "${PYTHON_BIN}" - <<PY
import json
p = "${TARGET_DIR}/configs/runtime.rk3588.json"
with open(p) as f:
    d = json.load(f)
d["models"]["calibration"] = "camera.yaml"
with open(p, "w") as f:
    json.dump(d, f, indent=2)
    f.write("\n")
PY
  echo "  -> Preserved calibrated ${TARGET_DIR}/configs/camera.yaml"
fi

echo "[2/5] Checking native RGA bridge..."
if [ ! -f "${TARGET_DIR}/build/liblighttrack_rga.so" ]; then
  (cd "${TARGET_DIR}" && "${PYTHON_BIN}" tools/build_rga.py)
else
  echo "  -> Existing ${TARGET_DIR}/build/liblighttrack_rga.so kept"
fi

echo "[3/5] Running unit tests on board..."
(cd "${TARGET_DIR}" && "${PYTHON_BIN}" -m unittest discover -s tests -p 'test_*.py')

echo "[4/5] Checking config syntax..."
(cd "${TARGET_DIR}" && "${PYTHON_BIN}" -m lighttrack_control --config configs/runtime.rk3588.json --check || true)

echo "[5/5] Restarting camera_starter.service (if installed)..."
if systemctl list-unit-files | grep -q "^camera_starter.service"; then
  sudo systemctl restart camera_starter.service
  sleep 2
  systemctl is-active camera_starter.service
else
  echo "  -> No systemd service found. Run manually:"
  echo "     cd ${TARGET_DIR} && ${PYTHON_BIN} -m lighttrack_control --config configs/runtime.rk3588.json"
fi
echo "DONE."
EOF
chmod +x "${KH}/install.sh"

COPYFILE_DISABLE=1 tar -czf "${DIST}/khadas-rk3588-pn-lighttrack.tar.gz" -C "${KH}" .

# ------------------------------------------------------------------------------
# 2. RK3576 (Buildroot C++17) standalone package
# ------------------------------------------------------------------------------
RK="${STAGE}/rk3576-cpp"
mkdir -p "${RK}/bin" "${RK}/models/rk3576" "${RK}/configs" "${RK}/docs"

if [ ! -x "${ROOT}/cpp/build_rk3576/lighttrack_rk3576" ]; then
  bash "${ROOT}/cpp/build_rk3576.sh"
fi

cp "${ROOT}/cpp/build_rk3576/lighttrack_rk3576" "${RK}/bin/"
cp "${ROOT}/cpp/build_rk3576/test_tracker_policies" "${RK}/bin/"
cp "${ROOT}/cpp/models/rk3576/lighttrack_init_rk3576_int8.rknn" "${RK}/models/rk3576/"
cp "${ROOT}/cpp/models/rk3576/lighttrack_update_rk3576_256_int8.rknn" "${RK}/models/rk3576/"
cp "${ROOT}/configs/runtime.rk3576.json" "${RK}/configs/"
cp "${ROOT}/configs/vehicle_quad_x_615_siyi_n7.json" "${RK}/configs/"
cp "${ROOT}/README.md" "${RK}/"
cp "${ROOT}/docs/ARCHITECTURE.md" "${RK}/docs/"

cat > "${RK}/run.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${DIR}/bin/lighttrack_rk3576" \
  --z-model "${DIR}/models/rk3576/lighttrack_init_rk3576_int8.rknn" \
  --x-model "${DIR}/models/rk3576/lighttrack_update_rk3576_256_int8.rknn" \
  "$@"
EOF
chmod +x "${RK}/run.sh"

COPYFILE_DISABLE=1 tar -czf "${DIST}/rk3576-cpp-pn-lighttrack.tar.gz" -C "${RK}" .

ls -lh "${DIST}/khadas-rk3588-pn-lighttrack.tar.gz" "${DIST}/rk3576-cpp-pn-lighttrack.tar.gz"
