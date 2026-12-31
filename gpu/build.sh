#!/usr/bin/env bash
# Compiles the kernels into gpu/kernels.fatbin, which is embedded in the library.
# Needs nvcc 13.2 Update 2 or later: from 12.8 until that one, a register can get a wrong value where
# threads diverge at two nested levels (section 2.4.1 of its release notes). Run it after a change in
# this folder. GPUs other than Blackwell then need a driver of the same CUDA version or newer.
set -euo pipefail
cd "$(dirname "$0")"
# Machine code for Blackwell (RTX 50) and PTX for the rest: the driver compiles that one on first
# use and caches it.
#
# With more than 96 registers per thread, only one block of the longest ranges fits in a processor
# instead of two (`MAX_REGISTERS` in src/game/gpu/cuda.rs is the limit for the PTX).
"${NVCC:-nvcc}" -std=c++17 -O3 -prec-div=false -ftz=true -maxrregcount=96 \
    -fatbin -compress-mode=size \
    -gencode arch=compute_75,code=compute_75 \
    -gencode arch=compute_120,code=sm_120 \
    -o kernels.fatbin kernels.cu
