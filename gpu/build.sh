#!/usr/bin/env bash
# Compiles the kernels into gpu/kernels.fatbin, which is embedded in the library.
# Needs nvcc 12.8 or later. Run it after a change in this folder.
set -euo pipefail
cd "$(dirname "$0")"
# Machine code for Blackwell (RTX 50) and PTX for the rest: the driver compiles that one on first
# use and caches it.
"${NVCC:-nvcc}" -std=c++17 -O3 -prec-div=false -fatbin -compress-mode=size \
    -gencode arch=compute_75,code=compute_75 \
    -gencode arch=compute_120,code=sm_120 \
    -o kernels.fatbin kernels.cu
