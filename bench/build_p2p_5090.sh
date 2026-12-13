#!/usr/bin/env bash
# CPU-only build for the opt-in standalone RTX 5090 experiment.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
target=${1:-"$here/libp2p_5090.so"}
mkdir -p "$(dirname "$target")"
work=$(mktemp -d "$(dirname "$target")/.build-p2p.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
lib="$work/libp2p_5090.so"
"${NVCC:-nvcc}" -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler=-fPIC,-fvisibility=default \
    --cudart shared "$here/p2p_5090.cu" -o "$lib"
nm -D --defined-only "$lib" | awk '
    $2 == "T" && $3 == "launch_moe_ag_5090" { found = 1; print }
    END { if (!found) { print "Missing exported launch_moe_ag_5090" > "/dev/stderr"; exit 1 } }
'
"${PYTHON:-python3}" - "$lib" <<'PY'
import ctypes
import sys
lib = ctypes.CDLL(sys.argv[1])
print("Resolved", lib.launch_moe_ag_5090.__name__)
PY
mv -f -- "$lib" "$target"
echo "Built $target"
