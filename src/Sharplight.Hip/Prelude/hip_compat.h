// Sharplight HIP compatibility layer: what the CUDA C++ Slang generates expects from the CUDA headers, on HIP (hiprtc,
// wave32 RDNA targets). HIP's own *_sync builtins insist on 64-bit masks while Slang's prelude and the kernels pass 32-bit
// ones (a warp has 32 lanes): the wave32 forms are defined here under sl_ names, and macros send the CUDA names to them.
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
typedef __hip_fp8_e4m3 __nv_fp8_e4m3;
typedef __hip_fp8_e5m2 __nv_fp8_e5m2;

__device__ __forceinline__ unsigned sl__activemask() { return __builtin_amdgcn_ballot_w32(true); }
__device__ __forceinline__ void sl__syncwarp(unsigned mask = 0xffffffffu) { __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); }
__device__ __forceinline__ unsigned sl__ballot_sync(unsigned mask, int predicate) { return __builtin_amdgcn_ballot_w32(predicate != 0) & mask; }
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
