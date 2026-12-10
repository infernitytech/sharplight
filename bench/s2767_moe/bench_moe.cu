// Harness of the expert-grouped FP8 decode GEMM (#2767; F8D_MOE of src/Sharplight.Shaders/Kernels/gemm_fp8_decode.cu): E experts of
// [N, K] block-scaled E4M3 weights in the split row layout (f8e4m3_b128r), TT tokens routed to S experts each (uniform, or skewed with
// SKEW > 0: expert popularity ~ 1 / (rank + 1)^SKEW over a fixed permutation), the routing scratch of moe_route (16-row tiles), x as
// quantize_fp8 rows per token (X_TOKEN=1, the gate / up form) or per item. Checked against a reference kernel; timed with events after an
// L2 flush (min / mean of ITERS), and back to back over COPIES copies of the expert stacks (the layers of a step). GB/s counts the touched
// experts' weight bytes.
// nvcc -O3 -arch=sm_120 -std=c++17 -DK=2048 -DN=512 -DDUAL=1 -DX_TOKEN=1 -DTT=64 [-DF8D_RF=.. -DF8D_KS=.. -DF8D_RT=.. -DF8D_DEPTH=..] bench_moe.cu
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#ifndef ITERS
#define ITERS 30
#endif
#ifndef TT
#define TT 64
#endif
#ifndef E
#define E 256
#endif
#ifndef S
#define S 8
#endif
#ifndef SKEW
#define SKEW 0.0
#endif
#ifndef COPIES
#define COPIES 4
#endif
#define TILE_M 16
#define ITEMS (TT * S)
#define MAXTILES (ITEMS / TILE_M + E < ITEMS ? ITEMS / TILE_M + E : ITEMS)
#define F8D_MOE 1
// The lowering's default shapes (GraphLowerer.Fp8MoeDecodeConfig): K split 4 ways from 16 K blocks, 2 from 8, short rows whole with
// all blocks in flight and 4 column tiles per block.
#define KB_ (K / 128)
#ifndef F8D_RF
#define F8D_RF 2
#endif
#ifndef F8D_KS
#define F8D_KS (KB_ >= 16 && KB_ % 4 == 0 ? 4 : KB_ >= 8 && KB_ % 2 == 0 ? 2 : 1)
#endif
#ifndef F8D_RT
#define F8D_RT (F8D_KS == 1 ? 4 : 2)
#endif
#ifndef F8D_DEPTH
#define F8D_DEPTH (F8D_KS == 4 ? 1 : F8D_KS == 2 ? 2 : (KB_ < 4 ? KB_ : 4))
#endif
#ifndef CT
#define CT (F8D_KS == 4 ? 1 : F8D_KS == 2 ? 2 : 4)
#endif
#ifndef F8D_NT
#define F8D_NT 2
#endif
#define Y_STRIDE N
#define EXPERT_BYTES ((unsigned long long)N * (K + K / 32))
#if DUAL
#define NM_EPI2(m0, m1, e, n) ((m0) / (1.0f + __expf(-(m0) * 1e-4f)) * (m1))
#else
#define NM_EPI1(m0, e, n, t, s) ((m0) * (0.25f + 0.0625f * (float)(s)))
#endif
#include "../../src/Sharplight.Shaders/Kernels/gemm_fp8_decode.cu"

static unsigned hash(unsigned x) { x *= 2654435761u; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15; return x; }

// y[item, n] for every item, from the logical codes / scales (x row r: token item / S with X_TOKEN, else item).
__global__ void ref(const unsigned char* xc, const float* xs, const unsigned char* wc, const float* ws, const unsigned char* wc2,
                    const float* ws2, const int* ids, float* y)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x, item = blockIdx.y;
    if (n >= N) return;
    int e = ids[item], r = X_TOKEN ? item / S : item;
    size_t wr = (size_t)e * N + n;
    float acc = 0, acc2 = 0;
    for (int kb = 0; kb < K / 128; kb++)
    {
        float s = 0, s2 = 0;
        for (int k = kb * 128; k < kb * 128 + 128; k++)
        {
            __nv_fp8_e4m3 a, b, c; a.__x = xc[(size_t)r * K + k]; b.__x = wc[wr * K + k]; c.__x = wc2[wr * K + k];
            s += (float)a * (float)b; s2 += (float)a * (float)c;
        }
        acc += s * xs[r * (K / 128) + kb] * ws[wr * (K / 128) + kb];
        acc2 += s2 * xs[r * (K / 128) + kb] * ws2[wr * (K / 128) + kb];
    }
#if DUAL
    y[(size_t)item * N + n] = acc / (1.0f + expf(-acc * 1e-4f)) * acc2;
#else
    y[(size_t)item * N + n] = acc * (0.25f + 0.0625f * (float)(item % S));
#endif
}

struct Logical { std::vector<unsigned char> c; std::vector<float> s; };
static Logical make(size_t rows, unsigned seed)
{
    Logical l; l.c.resize(rows * K); l.s.resize(rows * (K / 128));
    for (size_t i = 0; i < l.c.size(); i++) { unsigned x = hash((unsigned)i + seed * 0x9e3779b9u); l.c[i] = (x & 0x80) | (0x28 + (x >> 8) % 0x20); }
    for (size_t i = 0; i < l.s.size(); i++) l.s[i] = 0.5f + hash((unsigned)i ^ (seed << 20)) % 1000 / 1000.0f;
    return l;
}
static std::vector<unsigned char> rowsLayout(const Logical& l, size_t rows)
{
    size_t rs = K + K / 32; std::vector<unsigned char> b(rows * rs, 0);
    for (size_t r = 0; r < rows; r++) { memcpy(&b[r * rs], &l.c[r * K], K); memcpy(&b[r * rs + K], &l.s[r * (K / 128)], K / 32); }
    return b;
}
__global__ void flushRead(const uint4* p, size_t n, unsigned* out)
{
    unsigned acc = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = __ldcg(p + i); acc ^= v.x; }
    if (acc == 0x12345678) out[0] = acc;
}
template <typename T> static T* upload(const std::vector<T>& v) { T* d; cudaMalloc(&d, v.size() * sizeof(T)); cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return d; }

int main()
{
    // Routing: S distinct experts per token.
    std::vector<int> perm(E), ids(ITEMS);
    for (int e = 0; e < E; e++) perm[e] = e;
    std::sort(perm.begin(), perm.end(), [](int a, int b) { return hash(a + 77) < hash(b + 77); });
    std::vector<double> cdf(E);
    double tot = 0;
    for (int r = 0; r < E; r++) { tot += 1.0 / pow(r + 1.0, SKEW); cdf[r] = tot; }
    unsigned rng = 12345;
    for (int t = 0; t < TT; t++)
        for (int s = 0; s < S; s++)
            for (;;)
            {
                rng = hash(rng + 1);
                double u = (rng % 1000003) / 1000003.0 * tot;
                int r = (int)(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                int e = perm[std::min(r, E - 1)];
                bool dup = false;
                for (int q = 0; q < s; q++) dup |= ids[t * S + q] == e;
                if (!dup) { ids[t * S + s] = e; break; }
            }
    // moe_route's scratch: tiles of up to 16 items per expert in expert order, items sorted by expert (in item order).
    std::vector<unsigned> scratch(1 + 3 * MAXTILES + ITEMS, 0);
    unsigned tiles = 0, off = 0, touched = 0;
    for (int e = 0; e < E; e++)
    {
        std::vector<int> mine;
        for (int i = 0; i < ITEMS; i++) if (ids[i] == e) mine.push_back(i);
        if (!mine.empty()) touched++;
        for (size_t i = 0; i < mine.size(); i++) scratch[1 + 3 * MAXTILES + off + i] = mine[i];
        for (size_t b = 0; b < mine.size(); b += TILE_M)
        {
            scratch[1 + 3 * tiles] = e; scratch[2 + 3 * tiles] = off + b; scratch[3 + 3 * tiles] = std::min<size_t>(TILE_M, mine.size() - b); tiles++;
        }
        off += mine.size();
    }
    scratch[0] = tiles;
    const int XR = X_TOKEN ? TT : ITEMS;
    Logical x = make(XR, 1), w = make((size_t)E * N, 2), w2 = make((size_t)E * N, 3);
    unsigned char* dx = upload(rowsLayout(x, XR));
    auto lw = rowsLayout(w, (size_t)E * N), lw2 = rowsLayout(w2, (size_t)E * N);
    std::vector<unsigned char*> cw(COPIES), cw2(COPIES);
    for (int c = 0; c < COPIES; c++) { cw[c] = upload(lw); cw2[c] = DUAL ? upload(lw2) : nullptr; }
    unsigned* dscratch = upload(scratch);
    int* dids = upload(ids);
    size_t flushBytes = 256u << 20; void* flush; cudaMalloc(&flush, flushBytes);
    float* y; cudaMalloc(&y, (size_t)ITEMS * N * 4);
    cudaMemset(y, 0, (size_t)ITEMS * N * 4);
    F8dParams p; p.x = dx; p.w = cw[0];
#if DUAL
    p.w2 = cw2[0];
#endif
    p.scratch = dscratch; p.y = y; p.T = TT;
    // CT: column tiles per block (the kernel walks the block tiles from blockIdx.x in steps of gridDim.x).
#ifdef EXACT_GRID
    dim3 grid(F8D_TILES / CT, tiles);
#else
    dim3 grid(F8D_TILES / CT, MAXTILES);
#endif
    cudaFuncSetAttribute(gemm_fp8_decode, cudaFuncAttributeMaxDynamicSharedMemorySize, F8D_DYN_BYTES);
    gemm_fp8_decode<<<grid, F8D_THREADS, F8D_DYN_BYTES>>>(p);
    cudaError_t err = cudaDeviceSynchronize();
    if (err) { printf("error %s\n", cudaGetErrorString(err)); return 1; }
    {
        unsigned char *rc = upload(x.c), *rw = upload(w.c), *rw2 = upload(w2.c);
        float *rs = upload(x.s), *rws = upload(w.s), *rws2 = upload(w2.s), *yr; cudaMalloc(&yr, (size_t)ITEMS * N * 4);
        ref<<<dim3((N + 127) / 128, ITEMS), 128>>>(rc, rs, rw, rws, rw2, rws2, dids, yr);
        cudaDeviceSynchronize();
        std::vector<float> a((size_t)ITEMS * N), b((size_t)ITEMS * N);
        cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), yr, b.size() * 4, cudaMemcpyDeviceToHost);
        double maxe = 0, maxv = 0;
        for (size_t i = 0; i < a.size(); i++) { maxe = fmax(maxe, fabs(a[i] - b[i])); maxv = fmax(maxv, fabs(b[i])); }
        printf("  check: max err %.3g of max |y| %.3g%s\n", maxe, maxv, maxe > 1e-5 * maxv ? "  MISMATCH" : "");
    }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e9, sum = 0; int cnt = 0;
    for (int it = 0; it < ITERS; it++)
    {
        flushRead<<<328, 256>>>((const uint4*)flush, flushBytes / 16, (unsigned*)flush);
        cudaEventRecord(e0); gemm_fp8_decode<<<grid, F8D_THREADS, F8D_DYN_BYTES>>>(p); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (it > 2) { best = fmin(best, ms); sum += ms; cnt++; }
    }
    float rot = 1e9;
    for (int rep = 0; rep < 6; rep++)
    {
        cudaEventRecord(e0);
        for (int c = 0; c < COPIES; c++)
        {
            F8dParams q = p; q.w = cw[c];
#if DUAL
            q.w2 = cw2[c];
#endif
            gemm_fp8_decode<<<grid, F8D_THREADS, F8D_DYN_BYTES>>>(q);
        }
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (rep > 0) rot = fmin(rot, ms / COPIES);
    }
    double wbytes = (double)touched * EXPERT_BYTES * (DUAL ? 2 : 1);
    printf("T=%3d items=%d tiles=%u touched=%u K=%d N=%d dual=%d NT=%d RF=%d KS=%d RT=%d D=%d smem=%d CT=%d: flushed min %.1f mean %.1f us, back to back %.1f us = %.0f GB/s\n",
        TT, ITEMS, tiles, touched, K, N, DUAL, F8D_NT, F8D_RF, F8D_KS, F8D_RT, F8D_DEPTH, F8D_DYN_BYTES, CT, best * 1e3, sum / cnt * 1e3, rot * 1e3, wbytes / rot / 1e6);
}
