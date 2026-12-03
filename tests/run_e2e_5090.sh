#!/usr/bin/env bash
set -uo pipefail

export PATH="/home/aniya/issue6/rootfs/usr/local/cuda-13.0/bin:/home/aniya/issue6/rootfs/opt/venv/bin:${PATH}"
export CUDA_HOME="/home/aniya/issue6/rootfs/usr/local/cuda-13.0"
export LD_LIBRARY_PATH="/home/aniya/issue6/rootfs/opt/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/home/aniya/issue6/rootfs/usr/local/cuda-13.0/lib64"
# End-to-end verification suite for fish-scales-ops (V2) on RTX 5090
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_DIR}/python"
PY="/home/aniya/issue6/rootfs/opt/venv/bin/python"
REF_PY="/home/aniya/fso-030-kit/python"

cd "${REPO_DIR}"
FAIL=0

run_t() {
    local label="$1"
    shift
    echo "==================== ${label} ===================="
    if "$@"; then
        echo "[PASS] ${label}"
    else
        echo "[FAIL] ${label}"
        FAIL=$((FAIL + 1))
    fi
}

# 1. All 4 family parity & RTX 5090 CUDA-Graph perf benchmarks vs 0.3.0
run_t test_quant_parity       "$PY" tests/test_quant_parity.py --ref-python "$REF_PY"
run_t test_dense_parity       "$PY" tests/test_dense_parity.py --ref-python "$REF_PY"
run_t test_moe_parity         "$PY" tests/test_moe_parity.py   --ref-python "$REF_PY"
run_t test_attn_parity        "$PY" tests/test_attn_parity.py  --ref-python "$REF_PY" --bench

# 2. 2-GPU cross-device isolation (current_device==0, tensors on cuda:1, eager + graph)
run_t test_cross_device_2gpu  "$PY" tests/test_cross_device_2gpu.py

# 3. Frozen 0.3.0 contracts (including previously failing tests + GPU surface + CUDA graph + attention)
run_t frozen_batch_invariance "$PY" contracts/0.3.0/tests/test_batch_invariance.py
run_t frozen_misaligned_x     "$PY" contracts/0.3.0/tests/test_misaligned_x.py
for c in a b c d e f; do
    run_t "frozen_dense_v1_${c}" "$PY" contracts/0.3.0/tests/test_dense_v1.py --case "$c"
done
run_t frozen_public_surface   "$PY" contracts/0.3.0/tests/test_public_surface.py
run_t frozen_cuda_graph       "$PY" contracts/0.3.0/tests/test_cuda_graph.py
run_t frozen_moe_determinism  "$PY" contracts/0.3.0/tests/test_moe_layer_determinism_sm120.py
run_t frozen_attention_4files "$PY" tools/run_frozen_pytest.py \
    contracts/0.3.0/tests/attention/test_d256_smoke.py \
    contracts/0.3.0/tests/attention/test_mxfp8_page_size_sweep.py \
    contracts/0.3.0/tests/attention/test_mxfp8_paged_prefill.py \
    contracts/0.3.0/tests/attention/test_smoke.py

echo "==================== E2E SUMMARY: FAIL=${FAIL} ===================="
exit "${FAIL}"
