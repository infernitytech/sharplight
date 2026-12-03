// #1274 harness: one launch of the non-persistent grouped FP4 GEMM (F4_MOE, cp.async form) on random NVFP4 / NVFP4_GS data with random
// routing (8 experts, S slots), output rows written to argv[2]. KSRC is a kernel source with its specialization macros in front: a
// SHARPLIGHT_DUMP_KERNELS dump of gemm_fp4_native.cu, or the macros of one followed by the library file. run2.sh builds it as dumped (2 x 4
// warps) and with 4 x 2 warps and compares the outputs bit for bit (and a rerun). Usage: ./run2.sh <kernel.cu>; build by hand:
//   nvcc -O3 -std=c++17 -gencode arch=compute_120f,code=sm_120f -DKSRC='"kernel.cu"' -o h harness.cu && ./h <T> out.bin
// `cuobjdump -sass h | grep -c OMMA` should give 4 x F4_FM x F4_FN x (K / 256); more (copies in the store's branches) was the #1274 bug.
#if 0 // the dumped kernels carry their own F4N_EPI2
#define F4N_EPI2(a, b) ((a) * (b))
#endif
#include KSRC
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
static unsigned rng = 12345;
static unsigned rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
int main(int argc, char** argv)
{
    int T = atoi(argv[1]);
    const char* out = argv[2];
    const int E = 8;
    int items = T * S;
    int xrows = ((X_TOKEN ? T : items) + 127) / 128 * 128;
    size_t xbytes = (size_t)(xrows / 128) * F4_XGB;
    std::vector<unsigned char> hx(xbytes);
    for (size_t g = 0; g < xbytes / F4_XGB; g++)
    {
        unsigned char* b = hx.data() + g * F4_XGB;
        for (size_t i = 0; i < F4_XSO; i++) b[i] = rnd();
        for (size_t i = F4_XSO; i < F4_XGO; i++) b[i] = 0x30 + rnd() % 16;
        for (int r = 0; r < 128; r++) { float v = 1.0f + (rnd() % 100) / 100.0f; memcpy(b + F4_XGO + r * 4, &v, 4); }
    }
    size_t wbytes = (size_t)E * EXPERT_BYTES;
    std::vector<unsigned char> hw(wbytes, 0);
    for (int e = 0; e < E; e++)
    {
        unsigned char* we = hw.data() + (size_t)e * EXPERT_BYTES;
#if F4_WP
        for (int g = 0; g < N / 128; g++)
        {
            unsigned char* b = we + (size_t)g * 128 * F4_WRB;
            for (size_t i = 0; i < F4_XSO; i++) b[i] = rnd();
            for (size_t i = F4_XSO; i < F4_XGO; i++) b[i] = 0x30 + rnd() % 16;
#if F4_GS
            for (int r = 0; r < 128; r++) { float v = 0.5f + (rnd() % 100) / 100.0f; memcpy(b + F4_XGO + r * 4, &v, 4); }
#endif
        }
#else
        for (int n = 0; n < N; n++)
        {
            unsigned char* row = we + (size_t)n * F4_WRB;
            float gv = 0.5f + (rnd() % 100) / 100.0f;
            for (int blk = 0; blk < K / 64; blk++)
            {
                unsigned char* b = row + blk * F4_WBB;
#if F4_GS
                memcpy(b, &gv, 4); b += 4;
#endif
                for (int i = 0; i < 4; i++) b[i] = 0x30 + rnd() % 16;
                for (int i = 4; i < 36; i++) b[i] = rnd();
            }
        }
#endif
    }
    // routing
    std::vector<int> ex(items);
    for (int i = 0; i < items; i++) ex[i] = rnd() % E;
    std::vector<unsigned> route(F4_ROWBASE + items, 0);
    unsigned tiles = 0, off = 0;
    for (int e = 0; e < E; e++)
    {
        unsigned start = off;
        for (int i = 0; i < items; i++) if (ex[i] == e) route[F4_ROWBASE + off++] = i;
        for (unsigned s = start; s < off; s += F4_BM)
        {
            route[1 + 3 * tiles] = e; route[2 + 3 * tiles] = s; route[3 + 3 * tiles] = (off - s < F4_BM ? off - s : F4_BM);
            tiles++;
        }
    }
    route[0] = tiles;
    unsigned char *dx, *dw; unsigned* dr; float* dy;
    CK(cudaMalloc(&dx, xbytes)); CK(cudaMalloc(&dw, wbytes)); CK(cudaMalloc(&dr, route.size() * 4)); CK(cudaMalloc(&dy, (size_t)items * N * 4));
    CK(cudaMemcpy(dx, hx.data(), xbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dr, route.data(), route.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dy, 0xff, (size_t)items * N * 4));
    F4nParams p{};
    p.x = dx; p.w = dw;
#if DUAL
    p.w2 = dw;
#endif
    p.route = dr; p.y = dy; p.T = T;
    int smem = F4_STAGES * F4_STAGE_BYTES;
    CK(cudaFuncSetAttribute(gemm_fp4_native, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    dim3 grid(N / F4_BOUT, MAXTILES);
    gemm_fp4_native<<<grid, F4_THREADS, smem>>>(p);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> hy((size_t)items * N);
    CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
    FILE* f = fopen(out, "wb"); fwrite(hy.data(), 4, hy.size(), f); fclose(f);
    printf("tiles %u items %d\n", tiles, items);
    return 0;
}
