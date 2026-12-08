#pragma once
// Native 64-lane subgroups of the HIP target on CDNA (wave64: gfx90a / gfx942 / gfx950, #2077), included by common.slang when a kernel is
// compiled for CUDA C++ (SL_TARGET_CUDA, the HIP provider's Slang target) with SG == 64. Only the HIP provider lowers for 64-lane
// subgroups on that target (CUDA warps have 32 lanes; the C++ below refuses to compile without hip_compat.h's SL_HIP).
//
// Slang's CUDA forms of the wave operations assume 32-lane warps (WarpMask is an int, _getLaneId() is the thread index & 31, shuffles
// walk offsets 16..1). Here every wave operation the kernels use is redefined over the whole 64-lane wavefront with AMD's own
// operations: 64-bit ballots (__builtin_amdgcn_ballot_w64), ds_bpermute for lane reads and the reduction butterfly (xor 32 .. 1),
// readlane / readfirstlane. As on the other targets, a wave operation runs over the lanes active when it executes: with the whole
// wavefront active the butterfly (or scan) runs; otherwise the active lanes' values are read one by one in lane order (uniform loop
// over the 64-bit active mask), which never reads an inactive lane. Every lane of a reduction gets the same value (the butterfly is
// symmetric: op(a, b) and op(b, a) are equal for + * max min).
//
// QuadReadAcrossX / Y keep Slang's form: a shuffle by lane ^ 1 / ^ 2 within 32 lanes (hip_compat.h) stays in the quad on wave64.
#define SL_WAVE64 1

#define SL_WAVE64_PRELUDE R"(
#ifndef SL_WAVE64_PRELUDE_H
#define SL_WAVE64_PRELUDE_H
#ifndef SL_HIP
#error "64-lane subgroups (SG 64) are the HIP wave64 form of the kernels"
#endif
__device__ __forceinline__ unsigned long long sl_w64_active() { return __builtin_amdgcn_ballot_w64(true); }
__device__ __forceinline__ unsigned long long sl_w64_ballot(bool c) { return __builtin_amdgcn_ballot_w64(c); }
__device__ __forceinline__ unsigned sl_w64_lane() { return __lane_id(); }

// A value as 32-bit words (any trivially copyable type: scalars, vectors, structs), for the per-word lane moves.
template <class T> struct sl_w64_words { int w[(sizeof(T) + 3) / 4]; };
template <class T> __device__ __forceinline__ sl_w64_words<T> sl_w64_split(const T& v)
{
    sl_w64_words<T> r;
    __builtin_memset(&r, 0, sizeof(r));
    __builtin_memcpy(&r, &v, sizeof(T));
    return r;
}
template <class T> __device__ __forceinline__ T sl_w64_join(const sl_w64_words<T>& r)
{
    T v;
    __builtin_memcpy(&v, &r, sizeof(T));
    return v;
}
template <class T> __device__ __forceinline__ T sl_w64_zero()
{
    T v;
    __builtin_memset(&v, 0, sizeof(T));
    return v;
}
// The value of lane `lane` (mod 64) for each lane (ds_bpermute; the source lane must be active).
template <class T> __device__ __forceinline__ T sl_w64_bpermute(const T& v, unsigned lane)
{
    sl_w64_words<T> r = sl_w64_split(v);
#pragma unroll
    for (int i = 0; i < (int)((sizeof(T) + 3) / 4); i++) r.w[i] = __builtin_amdgcn_ds_bpermute((int)(lane << 2), r.w[i]);
    return sl_w64_join<T>(r);
}
// The value of lane `lane` (subgroup-uniform), for every lane (v_readlane).
template <class T> __device__ __forceinline__ T sl_w64_readlane(const T& v, unsigned lane)
{
    sl_w64_words<T> r = sl_w64_split(v);
#pragma unroll
    for (int i = 0; i < (int)((sizeof(T) + 3) / 4); i++) r.w[i] = __builtin_amdgcn_readlane(r.w[i], (int)lane);
    return sl_w64_join<T>(r);
}
template <class T> __device__ __forceinline__ T sl_w64_readfirst(const T& v)
{
    sl_w64_words<T> r = sl_w64_split(v);
#pragma unroll
    for (int i = 0; i < (int)((sizeof(T) + 3) / 4); i++) r.w[i] = __builtin_amdgcn_readfirstlane(r.w[i]);
    return sl_w64_join<T>(r);
}

// The binary operations of the reductions, on scalars and component-wise on HIP's vectors.
__device__ __forceinline__ float sl_w64_max2(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ float sl_w64_min2(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ double sl_w64_max2(double a, double b) { return fmax(a, b); }
__device__ __forceinline__ double sl_w64_min2(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ __half sl_w64_max2(__half a, __half b) { return __hmax(a, b); }
__device__ __forceinline__ __half sl_w64_min2(__half a, __half b) { return __hmin(a, b); }
template <class T> __device__ __forceinline__ T sl_w64_max2(T a, T b) { return a < b ? b : a; }
template <class T> __device__ __forceinline__ T sl_w64_min2(T a, T b) { return b < a ? b : a; }
template <class T, unsigned N> __device__ __forceinline__ HIP_vector_type<T, N> sl_w64_max2(const HIP_vector_type<T, N>& a, const HIP_vector_type<T, N>& b)
{
    T x[N], y[N];
    __builtin_memcpy(x, &a, sizeof(x));
    __builtin_memcpy(y, &b, sizeof(y));
#pragma unroll
    for (unsigned i = 0; i < N; i++) x[i] = sl_w64_max2(x[i], y[i]);
    HIP_vector_type<T, N> r = a;
    __builtin_memcpy(&r, x, sizeof(x));
    return r;
}
template <class T, unsigned N> __device__ __forceinline__ HIP_vector_type<T, N> sl_w64_min2(const HIP_vector_type<T, N>& a, const HIP_vector_type<T, N>& b)
{
    T x[N], y[N];
    __builtin_memcpy(x, &a, sizeof(x));
    __builtin_memcpy(y, &b, sizeof(y));
#pragma unroll
    for (unsigned i = 0; i < N; i++) x[i] = sl_w64_min2(x[i], y[i]);
    HIP_vector_type<T, N> r = a;
    __builtin_memcpy(&r, x, sizeof(x));
    return r;
}
struct sl_w64_op_add { template <class T> __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a + b; } };
struct sl_w64_op_mul { template <class T> __device__ __forceinline__ T operator()(const T& a, const T& b) const { return a * b; } };
struct sl_w64_op_max { template <class T> __device__ __forceinline__ T operator()(const T& a, const T& b) const { return sl_w64_max2(a, b); } };
struct sl_w64_op_min { template <class T> __device__ __forceinline__ T operator()(const T& a, const T& b) const { return sl_w64_min2(a, b); } };

// A reduction over the active lanes: the butterfly over 64 lanes when all are active, else the active lanes in lane order.
template <class T, class Op> __device__ __forceinline__ T sl_w64_reduce(T v, Op op)
{
    unsigned long long m = sl_w64_active();
    if (m == ~0ull)
    {
        const unsigned lane = sl_w64_lane();
#pragma unroll
        for (unsigned o = 32; o > 0; o >>= 1) v = op(v, sl_w64_bpermute(v, lane ^ o));
        return v;
    }
    T r = sl_w64_readlane(v, (unsigned)__builtin_ctzll(m));
    for (m &= m - 1; m != 0; m &= m - 1) r = op(r, sl_w64_readlane(v, (unsigned)__builtin_ctzll(m)));
    return r;
}
template <class T> __device__ __forceinline__ T sl_w64_sum(T v) { return sl_w64_reduce(v, sl_w64_op_add()); }
template <class T> __device__ __forceinline__ T sl_w64_product(T v) { return sl_w64_reduce(v, sl_w64_op_mul()); }
template <class T> __device__ __forceinline__ T sl_w64_max(T v) { return sl_w64_reduce(v, sl_w64_op_max()); }
template <class T> __device__ __forceinline__ T sl_w64_min(T v) { return sl_w64_reduce(v, sl_w64_op_min()); }

// Exclusive prefix sum over the active lanes below the caller (WavePrefixSum): a Hillis-Steele scan when all lanes are active.
template <class T> __device__ __forceinline__ T sl_w64_prefix_sum(T v)
{
    unsigned long long m = sl_w64_active();
    const unsigned lane = sl_w64_lane();
    if (m == ~0ull)
    {
#pragma unroll
        for (unsigned o = 1; o < 64; o <<= 1)
        {
            T y = sl_w64_bpermute(v, lane - o);
            if (lane >= o) v = v + y;
        }
        T e = sl_w64_bpermute(v, lane - 1);
        return lane == 0 ? sl_w64_zero<T>() : e;
    }
    T r = sl_w64_zero<T>();
    for (; m != 0; m &= m - 1)
    {
        const unsigned l = (unsigned)__builtin_ctzll(m);
        T y = sl_w64_readlane(v, l);
        if (l < lane) r = r + y;
    }
    return r;
}

template <class T> __device__ __forceinline__ T sl_w64_read_lane(T v, unsigned lane) { return sl_w64_bpermute(v, lane); }
__device__ __forceinline__ bool sl_w64_is_first() { return sl_w64_lane() == (unsigned)__builtin_ctzll(sl_w64_active()); }
__device__ __forceinline__ bool sl_w64_all(bool c) { return sl_w64_ballot(c) == sl_w64_active(); }
__device__ __forceinline__ bool sl_w64_any(bool c) { return sl_w64_ballot(c) != 0; }
__device__ __forceinline__ unsigned sl_w64_count(bool c) { return (unsigned)__builtin_popcountll(sl_w64_ballot(c)); }
__device__ __forceinline__ unsigned sl_w64_prefix_count(bool c)
{
    return (unsigned)__builtin_popcountll(sl_w64_ballot(c) & ((1ull << sl_w64_lane()) - 1ull));
}
__device__ __forceinline__ uint4 sl_w64_ballot4(bool c)
{
    const unsigned long long b = sl_w64_ballot(c);
    return make_uint4((unsigned)b, (unsigned)(b >> 32), 0u, 0u);
}
#endif
)"

// (Kernel macros name many short identifiers, e.g. N, K, T: everything here is prefixed.)
__generic<SlWT> SlWT sl_w64_sum(SlWT sl_v) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_sum($0)"; } }
__generic<SlWT> SlWT sl_w64_product(SlWT sl_v) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_product($0)"; } }
__generic<SlWT> SlWT sl_w64_max(SlWT sl_v) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_max($0)"; } }
__generic<SlWT> SlWT sl_w64_min(SlWT sl_v) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_min($0)"; } }
__generic<SlWT> SlWT sl_w64_prefix_sum(SlWT sl_v) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_prefix_sum($0)"; } }
__generic<SlWT> SlWT sl_w64_read_lane(SlWT sl_v, uint sl_l) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_read_lane($0, $1)"; } }
__generic<SlWT> SlWT sl_w64_read_first(SlWT sl_v) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_readfirst($0)"; } }
uint sl_w64_lane_index() { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_lane()"; } }
bool sl_w64_is_first_lane() { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_is_first()"; } }
bool sl_w64_all(bool sl_c) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_all($0)"; } }
bool sl_w64_any(bool sl_c) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_any($0)"; } }
uint sl_w64_count(bool sl_c) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_count($0)"; } }
uint sl_w64_prefix_count(bool sl_c) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_prefix_count($0)"; } }
uint4 sl_w64_ballot(bool sl_c) { __target_switch { case cuda: __requirePrelude(SL_WAVE64_PRELUDE); __intrinsic_asm "sl_w64_ballot4($0)"; } }

#define WaveGetLaneIndex() sl_w64_lane_index()
#define WaveGetLaneCount() 64u
#define WaveReadLaneAt(v, l) sl_w64_read_lane(v, uint(l))
#define WaveReadLaneFirst(v) sl_w64_read_first(v)
#define WaveActiveSum(v) sl_w64_sum(v)
#define WaveActiveMax(v) sl_w64_max(v)
#define WaveActiveMin(v) sl_w64_min(v)
#define WaveActiveProduct(v) sl_w64_product(v)
#define WaveActiveAllTrue(c) sl_w64_all(c)
#define WaveActiveAnyTrue(c) sl_w64_any(c)
#define WaveActiveCountBits(c) sl_w64_count(c)
#define WaveActiveBallot(c) sl_w64_ballot(c)
#define WaveIsFirstLane() sl_w64_is_first_lane()
#define WavePrefixSum(v) sl_w64_prefix_sum(v)
#define WavePrefixCountBits(c) sl_w64_prefix_count(c)

float wave_sum_f(float v) { return sl_w64_sum(v); }
float wave_max_f(float v) { return sl_w64_max(v); }
bool wave_first_lane() { return sl_w64_is_first_lane(); }
