// L2 prefetch of a weight's first bytes (#568, benchmarks §261): a detached launch (KernelLaunch.Detached) that the CUDA provider runs
// on a stream of its own, started after the launch before a latency-bound chain (decode attention) and joined only at the end of the
// step, so a bandwidth-bound matvec after the chain finds part of its weight in L2. The kernel reads nothing into registers and writes
// nothing: each thread issues bulk prefetches (cp.async.bulk.prefetch.L2, compute capability 9.0 and later) of PF_CHUNK bytes, and the
// launch lasts until they have drained (~270 GB/s per block on the RTX PRO 4500, §261.1).
//
// Parameters: the weight's address and the byte count to prefetch. The range is cut to 16-byte boundaries (the instruction's
// alignment): its start is rounded down (a weight lies in an allocation aligned to at least 256 bytes), its end down too.
// Macros: PF_CHUNK (bytes per instruction, a multiple of 16).

#ifndef PF_CHUNK
#define PF_CHUNK 16384
#endif

typedef unsigned int wpf_u32;
typedef unsigned long long wpf_u64;

struct WeightPrefetchParams
{
    const unsigned char* w;
    wpf_u32 bytes;
};

extern "C" __global__ void __launch_bounds__(32) weight_prefetch(WeightPrefetchParams p)
{
    wpf_u64 begin = (wpf_u64)p.w & ~(wpf_u64)15;
    wpf_u64 end = ((wpf_u64)p.w + p.bytes) & ~(wpf_u64)15;
    wpf_u64 stride = (wpf_u64)gridDim.x * blockDim.x * PF_CHUNK;
    for (wpf_u64 o = begin + ((wpf_u64)blockIdx.x * blockDim.x + threadIdx.x) * PF_CHUNK; o < end; o += stride)
    {
        wpf_u32 n = (wpf_u32)(end - o < PF_CHUNK ? end - o : PF_CHUNK);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(o), "r"(n) : "memory");
    }
}
