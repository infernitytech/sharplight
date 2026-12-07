# #1958: writes a copy of gemm_fp8_native.cu that records each block's start / end (%globaltimer, at the end of its K loop) and SM in
# g_tr, for bench_fp8.cu's TRACE=file; waves.py <file> summarizes the blocks wave by wave.
# usage: python3 mk_trace.py src/Sharplight.Shaders/Kernels/gemm_fp8_native.cu out.cu
import sys
s = open(sys.argv[1]).read()
a = '    extern __shared__ __align__(128) f8n_u8 smem[];'
s = s.replace(a, a + '\n    unsigned long long tstart; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tstart));', 1)
a = '    f8n_wait<0>();\n#if F8N_SLICES > 1\n#pragma unroll'
assert a in s
s = s.replace(a, '''    f8n_wait<0>();
    if (threadIdx.x == 0) { unsigned long long te; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(te)); unsigned sm; asm("mov.u32 %0, %%smid;" : "=r"(sm));
        unsigned b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); g_tr[b * 3] = tstart; g_tr[b * 3 + 1] = te; g_tr[b * 3 + 2] = sm; }
#if F8N_SLICES > 1
#pragma unroll''')
open(sys.argv[2], 'w').write('__device__ unsigned long long g_tr[3 * 8192];\n' + s)
