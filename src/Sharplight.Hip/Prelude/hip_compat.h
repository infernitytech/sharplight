// Sharplight HIP compatibility layer: what the CUDA C++ Slang generates expects from the CUDA headers, on HIP (hiprtc).
// The kernels' CUDA forms assume 32-lane warps (lane = thread index & 31, 32-bit masks, shuffles within 32 lanes). RDNA runs
// 32-lane wavefronts; CDNA (gfx9: MI200 / MI300 / MI350) runs 64-lane ones, where the same code runs as two logical 32-lane
// warps per wavefront: shuffles take a width of 32 (HIP's __shfl* stay within the lane's half), ballots and the active mask
// return the 32 bits of the lane's half (bits 32-63 of the 64-bit ballot for lanes 32-63), and a warp barrier is a wavefront
// barrier. HIP's own *_sync builtins insist on 64-bit masks while Slang's prelude and the kernels pass 32-bit ones: these forms
// are defined here under sl_ names, and macros send the CUDA names to them.
#define SL_HIP 1
typedef __hip_internal::int8_t int8_t;
typedef __hip_internal::uint8_t uint8_t;
typedef __hip_internal::int16_t int16_t;
typedef __hip_internal::uint16_t uint16_t;
typedef __hip_internal::int32_t int32_t;
typedef __hip_internal::uint32_t uint32_t;
typedef __hip_internal::int64_t int64_t;
typedef __hip_internal::uint64_t uint64_t;
typedef long intptr_t;
typedef unsigned long uintptr_t;
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
#if HIP_FP8_TYPE_OCP
typedef __hip_fp8_e4m3 __nv_fp8_e4m3;
typedef __hip_fp8_e5m2 __nv_fp8_e5m2;
#else
// gfx942 (MI300) has only the FNUZ 8-bit floats in HIP's headers (another exponent bias and NaN encoding). CUDA's types are the OCP
// formats the weights are stored in, so they are software OCP E4M3 / E5M2 here (conversions from float saturate to the largest
// finite value, as CUDA's __NV_SATFINITE constructors; NaN stays NaN). No kernel computes in them so far (Slang's prelude names them).
struct __nv_fp8_e4m3
{
    unsigned char __x;
    __nv_fp8_e4m3() = default;
    __device__ explicit __nv_fp8_e4m3(float f)
    {
        unsigned sign = __float_as_uint(f) >> 31 << 7;
        float a = fminf(fabsf(f), 448.0f);
        unsigned bits;
        if (f != f) { bits = 0x7f; }
        else if (a < 0.015625f) { bits = (unsigned)rintf(a * 512.0f); } // subnormal: m * 2^-9 (m = 8 is the smallest normal)
        else
        {
            int e;
            float m = frexpf(a, &e); // a = m * 2^e, m in [0.5, 1)
            unsigned q = (unsigned)rintf((m * 2.0f - 1.0f) * 8.0f);
            bits = (unsigned)(e - 1 + 7) << 3;
            bits = q == 8 ? bits + 8 : bits | q;
            bits = bits > 0x7e ? 0x7e : bits;
        }
        __x = (unsigned char)(bits | sign);
    }
    __device__ explicit __nv_fp8_e4m3(__half h) : __nv_fp8_e4m3(__half2float(h)) {}
    __device__ operator float() const
    {
        unsigned e = (__x >> 3) & 15, m = __x & 7;
        float v = e == 15 && m == 7 ? __int_as_float(0x7fc00000) : e == 0 ? m * 0.001953125f : ldexpf(1.0f + m * 0.125f, (int)e - 7);
        return __x & 0x80 ? -v : v;
    }
    __device__ operator __half() const { return __float2half((float)*this); }
};
struct __nv_fp8_e5m2
{
    unsigned char __x;
    __nv_fp8_e5m2() = default;
    __device__ explicit __nv_fp8_e5m2(float f)
    {
        // The upper byte of the half, rounded to nearest even; finite values saturate at 57344 (0x7b).
        unsigned h = __half_as_ushort(__float2half(fminf(fmaxf(f, -57344.0f), 57344.0f)));
        __x = f != f ? 0x7f : (unsigned char)((h + 0x7f + ((h >> 8) & 1)) >> 8);
    }
    __device__ explicit __nv_fp8_e5m2(__half h) : __nv_fp8_e5m2(__half2float(h)) {}
    __device__ operator float() const { return __half2float(__ushort_as_half((unsigned short)(__x << 8))); }
    __device__ operator __half() const { return __ushort_as_half((unsigned short)(__x << 8)); }
};
#endif

// The 32 bits of a 64-bit ballot that belong to the calling lane's logical warp (on wave32 the lane id is below 32: the low half).
__device__ __forceinline__ unsigned sl__warp_bits(unsigned long long ballot) { return __builtin_amdgcn_wavefrontsize() == 64 ? (unsigned)(ballot >> (__lane_id() & 32u)) : (unsigned)ballot; }
__device__ __forceinline__ unsigned sl__activemask() { return sl__warp_bits(__builtin_amdgcn_ballot_w64(true)); }
__device__ __forceinline__ void sl__syncwarp(unsigned mask = 0xffffffffu) { __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); }
__device__ __forceinline__ unsigned sl__ballot_sync(unsigned mask, int predicate) { return sl__warp_bits(__builtin_amdgcn_ballot_w64(predicate != 0)) & mask; }
__device__ __forceinline__ int sl__any_sync(unsigned mask, int predicate) { return sl__ballot_sync(mask, predicate) != 0; }
__device__ __forceinline__ int sl__all_sync(unsigned mask, int predicate) { return sl__ballot_sync(mask, predicate) == (mask & sl__activemask()); }
template<class T> __device__ __forceinline__ T sl__shfl_sync(unsigned mask, T v, int lane, int width = 32) { return __shfl(v, lane, width); }
template<class T> __device__ __forceinline__ T sl__shfl_xor_sync(unsigned mask, T v, int laneMask, int width = 32) { return __shfl_xor(v, laneMask, width); }
template<class T> __device__ __forceinline__ T sl__shfl_up_sync(unsigned mask, T v, unsigned delta, int width = 32) { return __shfl_up(v, delta, width); }
template<class T> __device__ __forceinline__ T sl__shfl_down_sync(unsigned mask, T v, unsigned delta, int width = 32) { return __shfl_down(v, delta, width); }

#define __activemask sl__activemask
#define __syncwarp sl__syncwarp
#define __ballot_sync sl__ballot_sync
#define __any_sync sl__any_sync
#define __all_sync sl__all_sync
#define __shfl_sync sl__shfl_sync
#define __shfl_xor_sync sl__shfl_xor_sync
#define __shfl_up_sync sl__shfl_up_sync
#define __shfl_down_sync sl__shfl_down_sync

// hiprtc's is_convertible helpers are host functions, so the implicit copy constructor of a __shared__ array of vectors
// (FixedArray<float4, N>) fails to instantiate HIP_vector_type's converting constructor in device code. A vector converts to
// its element type only when it has one element.
namespace __hip_internal
{
template <typename T, unsigned int N> struct is_convertible<HIP_vector_type<T, N>, T> : public integral_constant<bool, N == 1> {};
}

// __dp4a: four int8 (uint8) products summed into c (v_dot4 where the target has it).
__device__ __forceinline__ int __dp4a(int a, int b, int c) { return amd_mixed_dot(a, b, c, false); }
__device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) { return amd_mixed_dot(a, b, c, false); }

// Shifts of a vector by a vector of the other signedness (Slang shifts uint4 by int4): HIP's mixed-type vector operators
// make both operand orders candidates; these are more specialized than either and shift lane by lane.
#define SL_HIP_VECTOR_SHIFT(op)                                                                                          \
    template <typename T, typename U, typename __hip_internal::enable_if<!__hip_internal::is_same<T, U>::value>::type* = nullptr> \
    __device__ __forceinline__ HIP_vector_type<T, 2> operator op(const HIP_vector_type<T, 2>& a, const HIP_vector_type<U, 2>& s) \
    {                                                                                                                   \
        return HIP_vector_type<T, 2>(a.x op s.x, a.y op s.y);                                                           \
    }                                                                                                                   \
    template <typename T, typename U, typename __hip_internal::enable_if<!__hip_internal::is_same<T, U>::value>::type* = nullptr> \
    __device__ __forceinline__ HIP_vector_type<T, 3> operator op(const HIP_vector_type<T, 3>& a, const HIP_vector_type<U, 3>& s) \
    {                                                                                                                   \
        return HIP_vector_type<T, 3>(a.x op s.x, a.y op s.y, a.z op s.z);                                               \
    }                                                                                                                   \
    template <typename T, typename U, typename __hip_internal::enable_if<!__hip_internal::is_same<T, U>::value>::type* = nullptr> \
    __device__ __forceinline__ HIP_vector_type<T, 4> operator op(const HIP_vector_type<T, 4>& a, const HIP_vector_type<U, 4>& s) \
    {                                                                                                                   \
        return HIP_vector_type<T, 4>(a.x op s.x, a.y op s.y, a.z op s.z, a.w op s.w);                                   \
    }
SL_HIP_VECTOR_SHIFT(>>)
SL_HIP_VECTOR_SHIFT(<<)
#undef SL_HIP_VECTOR_SHIFT
