// The kernels are written as phases: `PAR(t) { ... }` runs its body once per thread of a block and
// `SYNC` separates two phases. With nvcc each thread runs the body once; with a host compiler the
// body is a loop over the threads. The host build runs the same kernels without a GPU (tests).
//
// A value that a thread carries from one phase to the next must be an `LV<T>` indexed by `t`.
#pragma once
#include "abi.h"

#ifdef __CUDACC__

#define FN __device__ __forceinline__
#define METHOD FN
#define PAR(t) for (u32 t = threadIdx.x, pfs_once = 1; pfs_once; pfs_once = 0)
#define SYNC __syncthreads()
#define WARP_SYNC __syncwarp()
extern __shared__ u32 pfs_shared[];
#define KERNEL(name, body) \
    extern "C" __global__ void name(Params p) { body(p, blockIdx.x, blockDim.x, pfs_shared); }

template <class T>
struct LV {
    T v;
    FN T& operator[](u32) { return v; }
};

struct alignas(16) f4 { float v[4]; };
struct alignas(16) u4 { u32 v[4]; };
struct alignas(8) s4 { u16 v[4]; };

template <class T>
FN const T* ptr(u64 p) { return reinterpret_cast<const T*>(p); }
template <class T>
FN T* mptr(u64 p) { return reinterpret_cast<T*>(p); }

FN f4 load_f4(const float* p) {
    float4 x = *reinterpret_cast<const float4*>(p);
    f4 r; r.v[0] = x.x; r.v[1] = x.y; r.v[2] = x.z; r.v[3] = x.w;
    return r;
}
FN void store_f4(float* p, const f4& a) {
    *reinterpret_cast<float4*>(p) = make_float4(a.v[0], a.v[1], a.v[2], a.v[3]);
}
FN u4 load_u4(const u32* p) {
    uint4 x = *reinterpret_cast<const uint4*>(p);
    u4 r; r.v[0] = x.x; r.v[1] = x.y; r.v[2] = x.z; r.v[3] = x.w;
    return r;
}
FN void store_u4(u32* p, const u4& a) {
    *reinterpret_cast<uint4*>(p) = make_uint4(a.v[0], a.v[1], a.v[2], a.v[3]);
}
FN s4 load_s4(const u16* p) {
    uint2 x = *reinterpret_cast<const uint2*>(p);
    s4 r;
    r.v[0] = (u16)(x.x & 0xffff); r.v[1] = (u16)(x.x >> 16);
    r.v[2] = (u16)(x.y & 0xffff); r.v[3] = (u16)(x.y >> 16);
    return r;
}
FN void store_s4(u16* p, const s4& a) {
    *reinterpret_cast<uint2*>(p) =
        make_uint2((u32)a.v[0] | ((u32)a.v[1] << 16), (u32)a.v[2] | ((u32)a.v[3] << 16));
}

FN float fmaxf_(float a, float b) { return fmaxf(a, b); }
FN float fabsf_(float a) { return fabsf(a); }
FN int round_i(float a) { return __float2int_rn(a); }
FN int trunc_i(float a) { return __float2int_rz(a); }
FN u32 trunc_u(float a) { return __float2uint_rz(a); }
FN float to_f(u32 a) { return __uint2float_rn(a); }
FN void shared_add(u32* p, u32 v) { atomicAdd(p, v); }

// Sum over the block. `tmp` holds one word per warp and must be free from the previous `SYNC` to
// the next one.
FN void block_sum(LV<float>& x, LV<float>& out, float* tmp, u32 threads) {
    float s = x.v;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    u32 w = threadIdx.x >> 5, nw = threads >> 5;
    if ((threadIdx.x & 31) == 0) tmp[w] = s;
    __syncthreads();
    if (nw == 1) {
        out.v = s;
    } else {
        float r = 0.f;
        for (u32 i = 0; i < nw; i++) r += tmp[i];
        out.v = r;
    }
}

// Exclusive scans of `x` and `y` over the block's threads, exact modulo 2^32, and their totals.
// Each `tmp` holds one word per warp, with the rules of `block_sum`.
FN void block_scan2(LV<u32>& x, LV<u32>& xout, LV<u32>& xtotal, u32* xtmp, LV<u32>& y,
                    LV<u32>& yout, LV<u32>& ytotal, u32* ytmp, u32 threads) {
    const u32 lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = threads >> 5;
    u32 a = x.v, b = y.v;
    for (u32 o = 1; o < 32; o <<= 1) {
        const u32 c = __shfl_up_sync(0xffffffffu, a, o), d = __shfl_up_sync(0xffffffffu, b, o);
        if (lane >= o) { a += c; b += d; }
    }
    if (lane == 31) { xtmp[w] = a; ytmp[w] = b; }
    __syncthreads();
    u32 before = 0, all = 0, ybefore = 0, yall = 0;
    for (u32 i = 0; i < nw; i++) {
        const u32 c = xtmp[i], d = ytmp[i];
        if (i < w) { before += c; ybefore += d; }
        all += c;
        yall += d;
    }
    xout.v = before + a - x.v;
    xtotal.v = all;
    yout.v = ybefore + b - y.v;
    ytotal.v = yall;
}

// Largest value of each warp.
FN void warp_max(LV<float>& x, u32) {
    float s = x.v;
    for (int o = 16; o; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
    x.v = s;
}

#else  // host

#include <math.h>
#include <string.h>

#define FN static inline
#define METHOD inline
#define PAR(t) for (u32 t = 0; t < threads; t++)
#define SYNC ((void)0)
#define WARP_SYNC ((void)0)
#define KERNEL(name, body) \
    static void name(const Params& p, u32 block, u32 threads, u32* mem) { body(p, block, threads, mem); }
#define PFS_HOST_THREADS 1024

template <class T>
struct LV {
    T v[PFS_HOST_THREADS];
    T& operator[](u32 t) { return v[t]; }
};

struct f4 { float v[4]; };
struct u4 { u32 v[4]; };
struct s4 { u16 v[4]; };

template <class T>
FN const T* ptr(u64 p) { return reinterpret_cast<const T*>(p); }
template <class T>
FN T* mptr(u64 p) { return reinterpret_cast<T*>(p); }

template <class R, class T>
FN R load4_(const T* p) { R r; memcpy(&r, p, sizeof r); return r; }
FN f4 load_f4(const float* p) { return load4_<f4>(p); }
FN void store_f4(float* p, const f4& a) { memcpy(p, &a, sizeof a); }
FN u4 load_u4(const u32* p) { return load4_<u4>(p); }
FN void store_u4(u32* p, const u4& a) { memcpy(p, &a, sizeof a); }
FN s4 load_s4(const u16* p) { return load4_<s4>(p); }
FN void store_s4(u16* p, const s4& a) { memcpy(p, &a, sizeof a); }

FN float fmaxf_(float a, float b) { return a > b ? a : b; }
FN float fabsf_(float a) { return fabsf(a); }
FN int round_i(float a) { return (int)lrintf(a); }
FN int trunc_i(float a) { return (int)a; }
FN u32 trunc_u(float a) { return (u32)a; }
FN float to_f(u32 a) { return (float)a; }
FN void shared_add(u32* p, u32 v) { *p += v; }

FN void block_sum(LV<float>& x, LV<float>& out, float*, u32 threads) {
    // The order of the GPU version: lanes pairwise, then warps.
    float all = 0.f;
    for (u32 w = 0; w < threads; w += 32) {
        float s[32];
        for (int i = 0; i < 32; i++) s[i] = x.v[w + i];
        for (int o = 16; o; o >>= 1) {
            float n[32];
            for (int i = 0; i < 32; i++) n[i] = s[i] + s[i ^ o];
            memcpy(s, n, sizeof s);
        }
        all += s[0];
    }
    for (u32 t = 0; t < threads; t++) out.v[t] = all;
}
FN void block_scan2(LV<u32>& x, LV<u32>& xout, LV<u32>& xtotal, u32*, LV<u32>& y, LV<u32>& yout,
                    LV<u32>& ytotal, u32*, u32 threads) {
    u32 run = 0, yrun = 0;
    for (u32 t = 0; t < threads; t++) {
        xout.v[t] = run;
        yout.v[t] = yrun;
        run += x.v[t];
        yrun += y.v[t];
    }
    for (u32 t = 0; t < threads; t++) { xtotal.v[t] = run; ytotal.v[t] = yrun; }
}
FN void warp_max(LV<float>& x, u32 threads) {
    for (u32 w = 0; w < threads; w += 32) {
        float s = x.v[w];
        for (int i = 1; i < 32; i++) s = fmaxf_(s, x.v[w + i]);
        for (int i = 0; i < 32; i++) x.v[w + i] = s;
    }
}

#endif

FN f4 zero_f4() { f4 r; r.v[0] = r.v[1] = r.v[2] = r.v[3] = 0.f; return r; }
