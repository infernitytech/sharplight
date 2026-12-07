
// ---- Sharplight HIP epilogue (after Slang's prelude, before the kernel) ----

// Slang's reductions without a result (red.* in PTX) as HIP atomics; the memory order argument is ignored (relaxed, as the
// kernels use them for counters and sums).
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_add(T* a, T v, int) { atomicAdd(a, v); }
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_min(T* a, T v, int) { atomicMin(a, v); }
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_max(T* a, T v, int) { atomicMax(a, v); }
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_and(T* a, T v, int) { atomicAnd(a, v); }
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_or(T* a, T v, int) { atomicOr(a, v); }
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_xor(T* a, T v, int) { atomicXor(a, v); }
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_inc(T* a, int) { atomicAdd(a, (T)1); }
template <typename T> __device__ __forceinline__ void __slang_atomic_reduce_dec(T* a, int) { atomicSub(a, (T)1); }

// HIP's thread and block indices are objects of builtin types without vector arithmetic; Slang's code computes with them as
// uint3 values ((blockIdx * blockDim + threadIdx).x), so the kernels see them as uint3.
__device__ __forceinline__ uint3 sl_thread_idx() { return make_uint3(threadIdx.x, threadIdx.y, threadIdx.z); }
__device__ __forceinline__ uint3 sl_block_idx() { return make_uint3(blockIdx.x, blockIdx.y, blockIdx.z); }
__device__ __forceinline__ uint3 sl_block_dim() { return make_uint3(blockDim.x, blockDim.y, blockDim.z); }
__device__ __forceinline__ uint3 sl_grid_dim() { return make_uint3(gridDim.x, gridDim.y, gridDim.z); }
#define threadIdx (sl_thread_idx())
#define blockIdx (sl_block_idx())
#define blockDim (sl_block_dim())
#define gridDim (sl_grid_dim())
