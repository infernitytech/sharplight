// #1965: #1954's harness plus ROUTE=shuffled (128 items per expert, a random set of items: the harness routing's row pattern with full tiles),
// WARM=1 (every launch on layer 0's weights), NOREADER=1 (no reader between launches), and for the experiment builds of experiments.patch
// (applied to the kernel; not kept): XEXP_TIMES (per-block start / end times to $XTIMES) and FOLLOW=1 (resets XEXP_FOLLOW's flags per launch).
// #1954: #1953's harness with EPIR=1 (build macro): the per-row epilogue form (NM_EPI1R, NM_EPI_ROW, NM_EPI_ROWS) of F4_EPIROW.
// #1953: the #1426 harness (bench/results/s1426/harness: Qwen3-30B-A3B's grouped NVFP4 down projection [128 x 768 -> 2048] at 2,048 tokens x
// 8 slots, synthetic codes, fixed synthetic routing, bf16 outputs compared bit for bit by checksum) with routing variants for #1953's
// measurements (environment):
//   ROUTE=balanced  every expert gets exactly 128 items (128 full routing tiles: no padding; the bound of any padding cut)
//   TILEH=n         routing tiles of at most n rows (the kernel's tile stays 128 rows; e.g. 64 / 32 / 16: cost of a tile by its rows)
//   EVEN=r          an expert's items split evenly over its tiles (row counts rounded up to multiples of r) instead of 128 + tail
//   DISTINCT=1      every routing tile reads its own weights (256 experts' stacks, at most 256 tiles): every weight read from DRAM
//   HIST=1          prints the routing tiles by rows
// and F4_XNORW (build macro): the epilogue without the router-weight factor. build.sh compiles a variant (MAXTILES 1200 for small TILEH).
// usage: ./moe_down [iters] [sigma] [seed]
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <nvrtc.h>
#include CFG
#define NM_EPI_FIELDS const float* rw;
#ifdef F4_XNORW
#define NM_EPI1(m0, e, n, t, s) (m0)
#else
#define NM_EPI1(m0, e, n, t, s) ((m0) * p.rw[(unsigned long long)(t) * S + (s)])
#endif
#ifdef EPIR
#define NM_EPI_ROWS 1
#define NM_EPI_ROW(i, t, s) p.rw[(unsigned long long)(t) * S + (s)]
#define NM_EPI1R(m0, e, n, r) ((m0) * (r)[0])
#endif
#include "../../../../src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu"

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static const int TOK = 2048, E = 128, ITEMS = TOK * S, LAYERS = 4;

// The slot sum's reader (as the residual Add + RmsNorm): per token the S bf16 rows summed into f32 (one row of N per block).
__global__ void reader(const unsigned short* y, float* out)
{
    const unsigned t = blockIdx.x;
    for (unsigned c = threadIdx.x * 8; c < N; c += blockDim.x * 8)
    {
        float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < S; s++)
        {
            uint4 v = *(const uint4*)(y + ((size_t)t * S + s) * N + c);
            unsigned w[4] = {v.x, v.y, v.z, v.w};
            for (int i = 0; i < 4; i++) { a[2 * i] += __uint_as_float(w[i] << 16); a[2 * i + 1] += __uint_as_float(w[i] & 0xFFFF0000u); }
        }
        for (int i = 0; i < 8; i++) out[(size_t)t * N + c + i] = a[i];
    }
}

int main(int argc, char** argv)
{
    int iters = argc > 1 ? atoi(argv[1]) : 50;
    double sigma = argc > 2 ? atof(argv[2]) : 0.5;
    int seed = argc > 3 ? atoi(argv[3]) : 1;
    std::mt19937 rng(seed);
    // Expert loads: lognormal weights; each token picks S distinct experts by weight.
    std::lognormal_distribution<double> ln(0.0, sigma);
    std::vector<double> wt(E);
    for (auto& v : wt) v = ln(rng);
    std::discrete_distribution<int> pick(wt.begin(), wt.end());
    std::vector<int> expertOf(ITEMS);
    const char* rm = getenv("ROUTE");
    for (int t = 0; t < TOK; t++)
    {
        if (rm && !strcmp(rm, "balanced")) { for (int s2 = 0; s2 < S; s2++) expertOf[t * S + s2] = (t * S + s2) % E; continue; }
        if (rm && !strcmp(rm, "shuffled")) continue;
        std::vector<int> chosen;
        while ((int)chosen.size() < S) { int e = pick(rng); if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e); }
        for (int s = 0; s < S; s++) expertOf[t * S + s] = chosen[s];
    }
    // ROUTE=shuffled (#1965): every expert gets 128 items (as balanced), but a random set of them (the harness routing's row pattern;
    // a token's slots may repeat an expert).
    if (rm && !strcmp(rm, "shuffled"))
    {
        std::vector<int> perm(ITEMS);
        for (int i = 0; i < ITEMS; i++) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < ITEMS; i++) expertOf[perm[i]] = i % E;
    }
    // moe_route's words: [0] tiles, [1 + 3i] {expert, offset, rows}, [1 + 3 MAXTILES + o] item (items sorted by expert, then item).
    std::vector<unsigned> route(1 + 3 * MAXTILES + ITEMS, 0);
    std::vector<std::vector<int>> per(E);
    for (int i = 0; i < ITEMS; i++) per[expertOf[i]].push_back(i);
    unsigned tiles = 0, off = 0, maxc = 0;
    for (int e = 0; e < E; e++)
    {
        maxc = std::max(maxc, (unsigned)per[e].size());
        size_t th = getenv("TILEH") ? atoi(getenv("TILEH")) : F4_BM;
        int even = getenv("EVEN") ? atoi(getenv("EVEN")) : 0;
        if (even)
        {
            size_t c = per[e].size(), nt = (c + th - 1) / th, r0 = 0;
            for (size_t j = 0; j < nt; j++)
            {
                // even split, rows rounded up to multiples of `even`
                size_t want = (c - r0 + (nt - j) - 1) / (nt - j);
                want = std::min(th, (want + even - 1) / even * even);
                size_t rows = std::min(want, c - r0);
                route[1 + 3 * tiles] = e; route[2 + 3 * tiles] = off + (unsigned)r0; route[3 + 3 * tiles] = (unsigned)rows;
                tiles++; r0 += rows;
            }
        }
        else
        for (size_t r0 = 0; r0 < per[e].size(); r0 += th)
        {
            route[1 + 3 * tiles] = e; route[2 + 3 * tiles] = off + (unsigned)r0; route[3 + 3 * tiles] = (unsigned)std::min<size_t>(th, per[e].size() - r0);
            tiles++;
        }
        for (int it : per[e]) route[1 + 3 * MAXTILES + off++] = it;
    }
    route[0] = tiles;
    const int EW = getenv("DISTINCT") ? 256 : E;
    if (getenv("DISTINCT")) for (unsigned i = 0; i < tiles; i++) route[1 + 3 * i] = i;
    if (getenv("HIST")) { int h[9] = {0}; for (unsigned i = 0; i < tiles; i++) h[(route[3 + 3 * i] + 15) / 16]++; for (int i = 1; i <= 8; i++) printf("rows<=%d: %d\n", i * 16, h[i]); }
    // Activations: ITEMS rows in 128-row groups (codes, scale plane, f32 global scales); weights: E x N rows of planar NVFP4_GS groups.
    size_t xBytes = (size_t)ITEMS / 128 * F4_XGB, wBytes = (size_t)EW * EXPERT_BYTES;
    std::vector<unsigned char> hx(xBytes), hw(wBytes);
    std::uniform_int_distribution<int> ub(0, 255), us(0x30, 0x40);
    auto fill = [&](std::vector<unsigned char>& b, size_t groups) {
        for (size_t g = 0; g < groups; g++)
        {
            unsigned char* p = b.data() + g * F4_XGB;
            for (size_t i = 0; i < F4_XSO; i++) p[i] = (unsigned char)ub(rng);
            for (size_t i = F4_XSO; i < F4_XGO; i++) p[i] = (unsigned char)us(rng);
            for (int r = 0; r < 128; r++) { float one = 1.0f; memcpy(p + F4_XGO + r * 4, &one, 4); }
        }
    };
    fill(hx, ITEMS / 128);
    fill(hw, (size_t)EW * N / 128);
    std::vector<float> hrw(ITEMS);
    for (auto& v : hrw) v = (float)(ub(rng) + 1) / 256.0f;
    unsigned char *dx, *dw; unsigned* dr; float* drw; unsigned short* dy;
    CK(cudaMalloc(&dx, xBytes)); CK(cudaMalloc(&dw, wBytes * LAYERS)); CK(cudaMalloc(&dr, route.size() * 4)); CK(cudaMalloc(&drw, ITEMS * 4));
    CK(cudaMalloc(&dy, (size_t)ITEMS * N * 2));
    CK(cudaMemcpy(dx, hx.data(), xBytes, cudaMemcpyHostToDevice));
    for (int l = 0; l < LAYERS; l++) CK(cudaMemcpy(dw + l * wBytes, hw.data(), wBytes, cudaMemcpyHostToDevice));
    float* dout; CK(cudaMalloc(&dout, (size_t)TOK * N * 4));
    CK(cudaMemcpy(dr, route.data(), route.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(drw, hrw.data(), ITEMS * 4, cudaMemcpyHostToDevice));
    F4nParams pl[LAYERS];
    for (int l = 0; l < LAYERS; l++) {
    F4nParams& p = pl[l];
    memset(&p, 0, sizeof p);
    p.x = dx; p.w = dw + l * wBytes;
    p.route = dr; p.y = (float*)dy; p.rw = drw; p.T = ITEMS;
    // The weight map: the stacks as E x N rows in 128-row groups, boxes of 64 bytes x F4_BOUT rows (several groups past 128), 64-byte swizzle.
    cuuint64_t dims[3] = {K / 2, 128, (cuuint64_t)EW * N / 128}, strides[2] = {K / 2, F4_XGB};
    cuuint32_t box[3] = {64, F4_BOUT < 128 ? F4_BOUT : 128, F4_BOUT > 128 ? F4_BOUT / 128 : 1}, es[3] = {1, 1, 1};
    CUresult cr = cuTensorMapEncodeTiled((CUtensorMap*)&p.mw, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, (void*)p.w, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr) { printf("tensor map: %d\n", cr); return 1; }
    }
    int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CUfunction fn = nullptr; CUmodule mod = nullptr;
    if (getenv("NVRTC_CFG"))
    {
        std::ifstream cf(getenv("NVRTC_CFG")), kf("../../../../src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu");
        std::stringstream src;
        src << cf.rdbuf() << "#define NM_EPI_FIELDS const float* rw;\n#ifdef F4_XNORW\n#define NM_EPI1(m0, e, n, t, s) (m0)\n#else\n#define NM_EPI1(m0, e, n, t, s) ((m0) * p.rw[(unsigned long long)(t) * S + (s)])\n#endif\n"
            "#ifdef EPIR\n#define NM_EPI_ROWS 1\n#define NM_EPI_ROW(i, t, s) p.rw[(unsigned long long)(t) * S + (s)]\n#define NM_EPI1R(m0, e, n, r) ((m0) * (r)[0])\n#endif\n" << kf.rdbuf();
        std::string text = src.str();
        nvrtcProgram prog; nvrtcCreateProgram(&prog, text.c_str(), "gemm_fp4_native.cu", 0, nullptr, nullptr);
        const char* opts[] = {"-arch=sm_120f", "-default-device", "-std=c++17", "-w", "-Xptxas=-v"};
        nvrtcResult rr = nvrtcCompileProgram(prog, 5, opts);
        size_t ls; nvrtcGetProgramLogSize(prog, &ls); std::string log(ls, 0); nvrtcGetProgramLog(prog, &log[0]);
        if (rr) { printf("nvrtc: %s\n", log.c_str()); return 1; }
        { std::istringstream ll(log); for (std::string line; std::getline(ll, line);) if (line.find("registers") != std::string::npos || line.find("spill") != std::string::npos) printf("nvrtc %s\n", line.c_str()); }
        size_t cs; nvrtcGetCUBINSize(prog, &cs); std::vector<char> cubin(cs); nvrtcGetCUBIN(prog, cubin.data());
        cuInit(0); CUresult lr = cuModuleLoadData(&mod, cubin.data()); if (lr) { printf("load %d\n", lr); return 1; }
        cuModuleGetFunction(&fn, mod, "gemm_fp4_native");
    }
    int smem = F4_AREG + F4_STAGES * (F4_STAGE_BYTES + 16) + 8;
    CK(cudaFuncSetAttribute(gemm_fp4_native, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    unsigned gy = (N + F4_BOUT - 1) / F4_BOUT, blocks = std::min<unsigned>((unsigned)sms * F4_MINB, tiles * gy);
    cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, gemm_fp4_native));
    printf("tile %dx%d warps %dx%d stages %d threads %d regs %d smem %d | routing tiles %u (max %u items/expert), %u blocks\n", F4_BM, F4_BN, F4_WM, F4_WN,
        F4_STAGES, F4_THREADS, fa.numRegs, smem, tiles, maxc, blocks);
    if (fn) cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem);
    CUdeviceptr progp = 0; size_t progb = 0;
    if (fn && getenv("FOLLOW")) cuModuleGetGlobal(&progp, &progb, mod, "xexp_prog");
    auto launch = [&](int l) {
        if (progp) cuMemsetD32Async(progp, 0, 256, 0);
        if (fn) { void* args[] = {&pl[l]}; cuLaunchKernel(fn, blocks, 1, 1, F4_THREADS, 1, 1, smem, 0, args, nullptr); }
        else gemm_fp4_native<<<blocks, F4_THREADS, smem>>>(pl[l]);
    };
    CK(cudaMemset(dy, 0, (size_t)ITEMS * N * 2));
    launch(0); CK(cudaDeviceSynchronize());
    std::vector<unsigned short> hy((size_t)ITEMS * N);
    CK(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost));
    unsigned long long h = 1469598103934665603ull;
    for (auto v : hy) { h ^= v; h *= 1099511628211ull; }
    // Per iteration: the GEMM over the next layer's weights (cold in L2: four layers of 114 MB), then the reader of its rows.
    std::vector<cudaEvent_t> ev(3 * iters);
    for (auto& e : ev) cudaEventCreate(&e);
    for (int i = 0; i < 8; i++) { launch(i % LAYERS); reader<<<TOK, 256>>>(dy, dout); }
    for (int i = 0; i < iters; i++)
    {
        cudaEventRecord(ev[3 * i]); launch(getenv("WARM") ? 0 : i % LAYERS); cudaEventRecord(ev[3 * i + 1]); if (!getenv("NOREADER")) reader<<<TOK, 256>>>(dy, dout); cudaEventRecord(ev[3 * i + 2]);
    }
    CK(cudaDeviceSynchronize());
    std::vector<float> g, r;
    for (int i = 0; i < iters; i++)
    {
        float a, b; cudaEventElapsedTime(&a, ev[3 * i], ev[3 * i + 1]); cudaEventElapsedTime(&b, ev[3 * i + 1], ev[3 * i + 2]);
        g.push_back(a * 1e3f); r.push_back(b * 1e3f);
    }
    std::sort(g.begin(), g.end()); std::sort(r.begin(), r.end());
    double flop = 2.0 * ITEMS * (double)N * K;
    printf("gemm median %.1f us (%.0f TFLOPS) min %.1f | reader median %.1f us | sum %.1f | checksum %016llx\n", g[iters / 2], flop / g[iters / 2] / 1e6, g[0],
        r[iters / 2], g[iters / 2] + r[iters / 2], h);
    cudaEventRecord(ev[0]); reader<<<TOK, 256>>>(dy, dout); cudaEventRecord(ev[1]); reader<<<TOK, 256>>>(dy, dout); cudaEventRecord(ev[2]); CK(cudaDeviceSynchronize());
#ifdef XEXP_TIMES
    if (mod)
    {
        CUdeviceptr tp; size_t tb; cuModuleGetGlobal(&tp, &tb, mod, "xexp_t");
        launch(0); CK(cudaDeviceSynchronize());
        std::vector<unsigned long long> ht(4 * 1024); cuMemcpyDtoH(ht.data(), tp, ht.size() * 8);
        unsigned long long t0 = ~0ull; for (unsigned b = 0; b < blocks; b++) t0 = std::min(t0, ht[4 * b]);
        FILE* tf = fopen(getenv("XTIMES") ? getenv("XTIMES") : "/tmp/xtimes.txt", "w");
        for (unsigned b = 0; b < blocks; b++) fprintf(tf, "%u %.2f %.2f %llu %llu %llu\n", b, (ht[4 * b] - t0) / 1e3, (ht[4 * b + 1] - t0) / 1e3, ht[4 * b + 2] >> 32, ht[4 * b + 2] & 0xffffffffull, ht[4 * b + 3]);
        fclose(tf);
    }
#endif
    { float a, b; cudaEventElapsedTime(&a, ev[0], ev[1]); cudaEventElapsedTime(&b, ev[1], ev[2]); printf("reader alone %.1f, again %.1f us\n", a * 1e3f, b * 1e3f); }
    return 0;
}
