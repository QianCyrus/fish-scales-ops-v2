#!/usr/bin/env bash
# End-to-end wheel packaging & out-of-tree isolated venv smoke verification.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

TMP_ROOT="$(mktemp -d -t fso_wheel_release_XXXXXX)"
trap 'rm -rf "${TMP_ROOT}"' EXIT

PKG_SRC="${TMP_ROOT}/python"
DIST_DIR="${TMP_ROOT}/dist"
VENV_DIR="${TMP_ROOT}/venv"
WORK_DIR="${TMP_ROOT}/outside_cwd"
mkdir -p "${DIST_DIR}" "${WORK_DIR}"

# Build in a clean staging copy so we never pollute REPO_ROOT/python with build/ or *.egg-info.
cp -a "${REPO_ROOT}/python" "${PKG_SRC}"
rm -rf "${PKG_SRC}/build" "${PKG_SRC}/dist" "${PKG_SRC}"/*.egg-info

echo "[wheel-test] Building wheel from staged copy of ${REPO_ROOT}/python ..."
(
  cd "${PKG_SRC}"
  CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -c "import sys, setuptools.build_meta as bm; bm.build_wheel(sys.argv[1])" "${DIST_DIR}" >/dev/null
)
WHLS=( "${DIST_DIR}"/*.whl )
if [[ "${#WHLS[@]}" -ne 1 ]]; then
  echo "[wheel-test] ERROR: expected 1 wheel in ${DIST_DIR}, found ${#WHLS[@]}" >&2
  exit 1
fi
WHL_PATH="${WHLS[0]}"
WHL_NAME="$(basename "${WHL_PATH}")"
echo "[wheel-test] Built: ${WHL_NAME}"

if [[ "${WHL_NAME}" == *-any.whl ]]; then
  echo "[wheel-test] ERROR: wheel emitted pure 'any' platform tag: ${WHL_NAME}" >&2
  exit 1
fi

echo "[wheel-test] Creating fresh temp venv outside source tree at ${VENV_DIR} ..."
CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
VENV_PY="${VENV_DIR}/bin/python"
VENV_SITE="$("${VENV_PY}" -c "import sysconfig; print(sysconfig.get_path('platlib'))")"
BASE_SITE="$("${PYTHON_BIN}" -c "import sysconfig; print(sysconfig.get_path('purelib'))")"

# Expose base torch / tvm_ffi dependencies offline without exposing any source-tree fish_scales_ops.
if [[ -e "${BASE_SITE}/fish_scales_ops" ]]; then
  echo "[wheel-test] ERROR: base site-packages already contains fish_scales_ops at ${BASE_SITE}" >&2
  exit 1
fi
printf '%s\n' "${BASE_SITE}" > "${VENV_SITE}/_fso_base_deps.pth"

echo "[wheel-test] Installing ${WHL_NAME} into ${VENV_SITE} ..."
CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -m pip install --no-deps --no-index --target "${VENV_SITE}" "${WHL_PATH}" >/dev/null

echo "[wheel-test] Running out-of-tree import & CPU contract smoke checks ..."
(
  cd "${WORK_DIR}"
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" FSO_PORTABLE=1 "${VENV_PY}" -W error::DeprecationWarning - "${VENV_SITE}" <<'PY'
import pathlib
import sys
import torch
import fish_scales_ops as fso
import fish_scales_ops.moe_shared as moe_shared
import fish_scales_ops.gdn as gdn
import fish_scales_ops.comm as comm

venv_site = pathlib.Path(sys.argv[1]).resolve()
fso_file = pathlib.Path(fso.__file__).resolve()
assert fso_file.is_relative_to(venv_site), f"Imported from outside venv: {fso_file}"
assert "cutlass" not in sys.modules, "cutlass must not be imported at runtime"
assert "tvm_ffi" not in sys.modules, "tvm_ffi must not be imported at import time"
assert fso.moe_shared is moe_shared
assert fso.gdn is gdn
assert fso.comm is comm
assert hasattr(torch.ops.fish_scales_ops_moe, "moe_layer_shared")
assert hasattr(torch.ops.fish_scales_ops_gdn, "gdn_decode")
assert hasattr(torch.ops.fish_scales_ops_gdn, "gdn_conv1d_update")
assert hasattr(torch.ops.fish_scales_ops_comm, "p2p_allreduce")
print("[wheel-test] Installed wheel origin:", fso_file)
print("[wheel-test] build_info:", fso.build_info())
PY
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" FSO_PORTABLE=1 "${VENV_PY}" "${REPO_ROOT}/contracts/0.3.0/tests/test_public_surface.py"
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" FSO_PORTABLE=1 "${VENV_PY}" "${REPO_ROOT}/tools/snapshot_contract.py" --check "${REPO_ROOT}/contracts/0.3.0"
)
echo "[wheel-test] PASS (${WHL_NAME})"
