// #2769: the grouped NVFP4 expert GEMM (gemm_fp4_native.cu F4_MOE) at batched-decode sizes — Qwen4-35B-A3B's experts (256 experts,
// 8 slots, hidden 2048, expert width 512) at 64 tokens: the dual gate / up [256 x 2048 -> 512] x 2 (SiLU·mul epilogue, bf16 per-item rows,
// x per token) or the down projection [256 x 512 -> 2048] (router-weight epilogue, f32 per-item rows, x per item). Synthetic codes,
// synthetic routing, outputs compared by checksum (the same products bit for bit = the same checksum). Weights rotate over LAYERS copies so
// every launch reads them from DRAM (LAYERS, default 8: 2.4 GB of gate / up stacks against the 128 MB L2). Environment:
//   ROUTE=uniform (default: each token picks S distinct experts uniformly) | subset (D=n: from n experts only) | lognormal (SIGMA)
//   TOK=n tokens (64), TILEH=n routing tile rows (F4_BM), HIST=1 the routing tiles by rows
// build.sh compiles a variant; usage: ./bin_<name> [iters] [seed]
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include CFG
#if DUAL
static __device__ __forceinline__ float sl_epi2(float m0, float m1) { return m0 / (1.0f + __expf(-m0)) * m1; }
#define F4N_EPI2(a, b) sl_epi2(a, b)
#else
#define NM_EPI_FIELDS const float* rw;
#define NM_EPI1(m0, e, n, t, s) ((m0) * p.rw[(unsigned long long)(t) * S + (s)])
#endif
#include "../../../../src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu"

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static const int E = 256;
static int LAYERS = 8;

static void encode(CUtensorMap* m, const void* w)
{
    cuuint64_t dims[3] = {K / 2, 128, (cuuint64_t)E * N / 128}, strides[2] = {K / 2, F4_XGB};
    cuuint32_t box[3] = {64, F4_BOUT < 128 ? F4_BOUT : 128, F4_BOUT > 128 ? F4_BOUT / 128 : 1}, es[3] = {1, 1, 1};
    CUresult cr = cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, (void*)w, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr) { printf("tensor map: %d\n", cr); exit(1); }
}

int main(int argc, char** argv)
{
    int iters = argc > 1 ? atoi(argv[1]) : 200;
    int seed = argc > 2 ? atoi(argv[2]) : 1;
    if (getenv("LAYERS")) LAYERS = atoi(getenv("LAYERS"));
    const int TOK = getenv("TOK") ? atoi(getenv("TOK")) : 64, ITEMS = TOK * S;
    std::mt19937 rng(seed);
    const char* rm = getenv("ROUTE") ? getenv("ROUTE") : "uniform";
    int D = getenv("D") ? atoi(getenv("D")) : E;
    std::vector<double> wt(E, 1.0);
    if (!strcmp(rm, "lognormal")) { std::lognormal_distribution<double> ln(0.0, getenv("SIGMA") ? atof(getenv("SIGMA")) : 1.0); for (auto& v : wt) v = ln(rng); }
    if (!strcmp(rm, "subset")) { std::vector<int> ids(E); for (int i = 0; i < E; i++) ids[i] = i; std::shuffle(ids.begin(), ids.end(), rng); for (int i = 0; i < E; i++) wt[ids[i]] = i < D ? 1.0 : 0.0; }
    std::discrete_distribution<int> pick(wt.begin(), wt.end());
    std::vector<int> expertOf(ITEMS);
    for (int t = 0; t < TOK; t++)
    {
        std::vector<int> chosen;
        while ((int)chosen.size() < S) { int e = pick(rng); if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e); }
        for (int s = 0; s < S; s++) expertOf[t * S + s] = chosen[s];
    }
    // moe_route's words: [0] tiles, [1 + 3i] {expert, offset, rows}, [1 + 3 MAXTILES + o] item (items sorted by expert, then item).
    std::vector<unsigned> route(1 + 3 * MAXTILES + ITEMS, 0);
    std::vector<std::vector<int>> per(E);
    for (int i = 0; i < ITEMS; i++) per[expertOf[i]].push_back(i);
    unsigned tiles = 0, off = 0, maxc = 0, distinct = 0;
    size_t th = getenv("TILEH") ? atoi(getenv("TILEH")) : F4_BM;
    for (int e = 0; e < E; e++)
    {
        maxc = std::max(maxc, (unsigned)per[e].size());
        distinct += !per[e].empty();
        for (size_t r0 = 0; r0 < per[e].size(); r0 += th)
        {
            route[1 + 3 * tiles] = e; route[2 + 3 * tiles] = off + (unsigned)r0; route[3 + 3 * tiles] = (unsigned)std::min<size_t>(th, per[e].size() - r0);
            tiles++;
        }
        for (int it : per[e]) route[1 + 3 * MAXTILES + off++] = it;
    }
    route[0] = tiles;
    if (getenv("HIST")) { std::vector<int> h(F4_BM + 1); for (unsigned i = 0; i < tiles; i++) h[route[3 + 3 * i]]++; for (int i = 1; i <= F4_BM; i++) if (h[i]) printf("rows %d: %d tiles\n", i, h[i]); }
    // Activations: rows in 128-row groups (codes, scale plane, f32 global scales); weights: E x N rows of planar NVFP4_GS groups.
    const int XR = X_TOKEN ? TOK : ITEMS;
    size_t xGroups = (XR + 127) / 128, xBytes = xGroups * F4_XGB, wBytes = (size_t)E * EXPERT_BYTES;
    std::vector<unsigned char> hx(xBytes), hw(wBytes);
    std::uniform_int_distribution<int> ub(0, 255), us(0x30, 0x40);
    auto fill = [&](std::vector<unsigned char>& b, size_t groups) {
        for (size_t g = 0; g < groups; g++)
        {
            unsigned char* p = b.data() + g * F4_XGB;
            for (size_t i = 0; i < F4_XSO; i++) p[i] = (unsigned char)ub(rng);
            for (size_t i = F4_XSO; i < F4_XGO; i++) p[i] = (unsigned char)us(rng);
            for (int r = 0; r < 128; r++) { float one = 0.25f; memcpy(p + F4_XGO + r * 4, &one, 4); }
        }
    };
    fill(hx, xGroups);
    fill(hw, (size_t)E * N / 128);
    std::vector<float> hrw(ITEMS);
    for (auto& v : hrw) v = (float)(ub(rng) + 1) / 256.0f;
    unsigned char *dx, *dw; unsigned* dr; float* drw; float* dy;
    const int STACKS = DUAL ? 2 : 1;
    CK(cudaMalloc(&dx, xBytes)); CK(cudaMalloc(&dw, wBytes * LAYERS * STACKS)); CK(cudaMalloc(&dr, route.size() * 4)); CK(cudaMalloc(&drw, ITEMS * 4));
    const size_t yBytes = (size_t)ITEMS * N * 4;
    CK(cudaMalloc(&dy, yBytes));
    CK(cudaMemcpy(dx, hx.data(), xBytes, cudaMemcpyHostToDevice));
    for (int l = 0; l < LAYERS * STACKS; l++) CK(cudaMemcpy(dw + l * wBytes, hw.data(), wBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dr, route.data(), route.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(drw, hrw.data(), ITEMS * 4, cudaMemcpyHostToDevice));
    std::vector<F4nParams> pl(LAYERS);
    for (int l = 0; l < LAYERS; l++)
    {
        F4nParams& p = pl[l];
        memset(&p, 0, sizeof p);
        p.x = dx; p.w = dw + (size_t)l * STACKS * wBytes;
        p.route = dr; p.y = dy; p.T = XR;
#if DUAL
        p.w2 = p.w + wBytes;
        encode((CUtensorMap*)&p.mw2, p.w2);
#else
        p.rw = drw;
#endif
        encode((CUtensorMap*)&p.mw, p.w);
    }
    int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
#ifdef F4_SMEM
    int smem = F4_SMEM;
#else
    int smem = F4_AREG + F4_STAGES * (F4_STAGE_BYTES + 16) + 8;
#endif
    CK(cudaFuncSetAttribute(gemm_fp4_native, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    unsigned gy = (N + F4_BOUT - 1) / F4_BOUT;
    unsigned blocks = std::min<unsigned>((unsigned)sms * F4_MINB, tiles * gy);
    if (getenv("BLOCKS")) blocks = std::min<unsigned>(atoi(getenv("BLOCKS")), tiles * gy);
    cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, gemm_fp4_native));
    double bytes = (double)distinct * EXPERT_BYTES * STACKS;
    printf("tile %dx%d warps %dx%d stages %d threads %d regs %d smem %d | %d tokens, %u experts, %u routing tiles (max %u items/expert), %u pairs, %u blocks\n",
        F4_BM, F4_BN, F4_WM, F4_WN, F4_STAGES, F4_THREADS, fa.numRegs, smem, TOK, distinct, tiles, maxc, tiles * gy, blocks);
    auto launch = [&](int l) { gemm_fp4_native<<<blocks, F4_THREADS, smem>>>(pl[l]); };
    CK(cudaMemset(dy, 0, yBytes));
    launch(0); CK(cudaDeviceSynchronize());
    std::vector<unsigned> hy(yBytes / 4);
    CK(cudaMemcpy(hy.data(), dy, yBytes, cudaMemcpyDeviceToHost));
    unsigned long long h = 1469598103934665603ull;
    for (auto v : hy) { h ^= v; h *= 1099511628211ull; }
    std::vector<cudaEvent_t> ev(2 * iters);
    for (auto& e : ev) cudaEventCreate(&e);
    for (int i = 0; i < 10; i++) launch(i % LAYERS);
    for (int i = 0; i < iters; i++) { cudaEventRecord(ev[2 * i]); launch(i % LAYERS); cudaEventRecord(ev[2 * i + 1]); }
    CK(cudaDeviceSynchronize());
    std::vector<float> g;
    for (int i = 0; i < iters; i++) { float a; cudaEventElapsedTime(&a, ev[2 * i], ev[2 * i + 1]); g.push_back(a * 1e3f); }
    std::sort(g.begin(), g.end());
    printf("gemm median %.1f us min %.1f | weights %.1f MB, %.0f GB/s | checksum %016llx\n", g[iters / 2], g[0], bytes / 1e6, bytes / g[iters / 2] / 1e3, h);
    return 0;
}
