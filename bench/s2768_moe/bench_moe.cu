// Harness of the expert-grouped int4 decode GEMM (#2768; src/Sharplight.Shaders/Kernels/gemm_q4z_moe_decode.cu): E experts of [N, K]
// Q4Z_G32 weights (20-byte blocks { f16 d; f16 z; u8 qs[16] }, integer zero points), TT tokens routed to S experts each (uniform, or
// skewed with SKEW > 0: expert popularity ~ 1 / (rank + 1)^SKEW over a fixed permutation), the routing scratch of moe_route (16-row
// tiles), x as f16 rows per token (X_TOKEN=1, the gate / up form) or per item. Checked against a reference kernel over the same f16
// weights; timed with events after an L2 flush (min / mean of ITERS), and back to back over COPIES copies of the expert stacks (the
// layers of a step). GB/s counts the touched experts' weight bytes.
// #2894: TILE_M (routing tile rows, 16; Q4D_NT follows), DEDUP=1 (one tile per expert: the time of a single pass over each touched
// expert, wrong results), WARMUP=n (launches before timing), KERNEL_FILE=path (a modified kernel copy, e.g. bench/s2894/ablation.cu), TRACE
// (with a copy that fills Q4dParams.trace: per block globaltimer stamps into $TRACE_FILE, one launch after an L2 flush, or warm with TRACE_WARM).
// #2903: Q4D_FMT=161 runs the compact experts (Q4Z_G32C, WeightRepack.Q4zG32Compact: the same values in 148-byte blocks of 256); the
// check line's y hash (the bits of every output) must equal Q4D_FMT=61's (the stored blocks) for the same shape.
// #2904: with KERNEL_FILE=bench/s2904/ws.cu and Q4D_WSP=1 (the persistent warp-specialized form) the grid is the resident blocks (WSP_BLOCKS
// per SM, else the occupancy); the result line's WS field is Q4D_WS * (1 + 2 Q4D_WSP + 4 (1 - Q4D_WSB)).
// nvcc -O3 -arch=sm_120 -std=c++17 -DK=2048 -DN=512 -DDUAL=1 -DX_TOKEN=1 -DTT=64 [-DQ4D_RF=.. -DQ4D_KS=.. -DQ4D_RT=.. -DQ4D_SG=..] bench_moe.cu
#include <cuda_runtime.h>
#include <cuda_fp16.h>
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
#ifndef TILE_M
#define TILE_M 16
#endif
#ifndef DEDUP
#define DEDUP 0
#endif
#define ITEMS (TT * S)
#define MAXTILES (ITEMS / TILE_M + E < ITEMS ? ITEMS / TILE_M + E : ITEMS)
// The lowering's default shapes (GraphLowerer.Q4zMoeDecodeConfig).
#define NB_ (K / 32)
#ifndef Q4D_RF
#define Q4D_RF 2
#endif
#ifndef Q4D_KS
#define Q4D_KS (NB_ >= 32 && NB_ % 16 == 0 ? 2 : 1)
#endif
#ifndef Q4D_RT
#define Q4D_RT 2
#endif
#ifndef Q4D_SG
#define Q4D_SG (NB_ % 8 == 0 ? 8 : 4)
#endif
#ifndef Q4D_STAGES
#define Q4D_STAGES 2
#endif
#ifndef CT
#define CT (Q4D_KS == 1 ? 2 : 1)
#endif
#ifndef Q4D_NT
#define Q4D_NT (TILE_M / 8)
#endif
#define Y_STRIDE N
#if defined(Q4D_FMT) && Q4D_FMT == 161
#define EXPERT_BYTES ((unsigned long long)N * (K / 256) * 148)
#else
#define EXPERT_BYTES ((unsigned long long)N * (K / 32) * 20)
#endif
#if DUAL
#define NM_EPI2(m0, m1, e, n) ((m0) / (1.0f + __expf(-(m0) * 1e-1f)) * (m1))
#else
#define NM_EPI1(m0, e, n, t, s) ((m0) * (0.25f + 0.0625f * (float)(s)))
#endif
#ifdef KERNEL_FILE
#define Q4H_STR2(x) #x
#define Q4H_STR(x) Q4H_STR2(x)
#include Q4H_STR(KERNEL_FILE)
#else
#include "../../src/Sharplight.Shaders/Kernels/gemm_q4z_moe_decode.cu"
#endif
#ifndef Q4D_XNT
#define Q4D_XNT Q4D_NT
#endif
// #2904: the warp-specialized form's macros (bench/s2904/ws.cu), 0 for kernels without it.
#ifndef Q4D_WS
#define Q4D_WS 0
#endif
#ifndef Q4D_WSP
#define Q4D_WSP 0
#endif
#ifndef Q4D_WSB
#define Q4D_WSB 1
#endif

static unsigned hash(unsigned x) { x *= 2654435761u; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15; return x; }

// y[item, n] for every item from the decoded f16 weights (x row r: token item / S with X_TOKEN, else item).
__global__ void ref(const __half* x, const __half* w, const __half* w2, const int* ids, float* y)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x, item = blockIdx.y;
    if (n >= N) return;
    int e = ids[item], r = X_TOKEN ? item / S : item;
    size_t wr = (size_t)e * N + n;
    float acc = 0, acc2 = 0;
    for (int k = 0; k < K; k++)
    {
        float a = __half2float(x[(size_t)r * K + k]);
        acc += a * __half2float(w[wr * K + k]);
        acc2 += a * __half2float(w2[wr * K + k]);
    }
#if DUAL
    y[(size_t)item * N + n] = acc / (1.0f + expf(-acc * 1e-1f)) * acc2;
#else
    y[(size_t)item * N + n] = acc * (0.25f + 0.0625f * (float)(item % S));
#endif
}

// Q4Z_G32 rows and their decoded f16 values (d * (q - z), rounded once as the kernel's decode).
static void make(size_t rows, unsigned seed, std::vector<unsigned char>& blocks, std::vector<__half>& values)
{
    blocks.assign(rows * (K / 32) * 20, 0); values.resize(rows * K);
    for (size_t r = 0; r < rows; r++)
        for (int b = 0; b < K / 32; b++)
        {
            unsigned char* blk = &blocks[(r * (K / 32) + b) * 20];
            unsigned hsh = hash((unsigned)(r * (K / 32) + b) + seed * 0x9e3779b9u);
            __half d = __float2half(0.004f + (hsh % 1000) / 100000.0f), z = __float2half((float)((hsh >> 12) % 16));
            memcpy(blk, &d, 2); memcpy(blk + 2, &z, 2);
            for (int i = 0; i < 16; i++) blk[4 + i] = (unsigned char)hash(hsh + i);
            for (int i = 0; i < 32; i++)
            {
                int q = i < 16 ? blk[4 + i] & 15 : blk[4 + i - 16] >> 4;
                values[r * K + b * 32 + i] = __float2half_rn(__half2float(d) * (float)(q - (int)__half2float(z)));
            }
        }
}
// Q4Z_G32 rows → Q4Z_G32C rows (WeightRepacker.CompactQ4z): per 256 values { u8 qs[4][16]; f16 d[8]; u8 z[4]; u8 qs[4][16] }.
static std::vector<unsigned char> compact(const std::vector<unsigned char>& src)
{
    size_t blocks = src.size() / 160;
    std::vector<unsigned char> dst(blocks * 148, 0);
    for (size_t b = 0; b < blocks; b++)
        for (int i = 0; i < 8; i++)
        {
            const unsigned char* g = &src[(b * 8 + i) * 20];
            unsigned char* o = &dst[b * 148];
            memcpy(o + 16 * i + (i >= 4 ? 20 : 0), g + 4, 16);
            memcpy(o + 64 + 2 * i, g, 2);
            __half z; memcpy(&z, g + 2, 2);
            o[80 + i / 2] |= (unsigned char)((int)__half2float(z) << (4 * (i & 1)));
        }
    return dst;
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
        for (size_t b = 0; b < (DEDUP ? std::min<size_t>(mine.size(), 1) : mine.size()); b += TILE_M)
        {
            scratch[1 + 3 * tiles] = e; scratch[2 + 3 * tiles] = off + b; scratch[3 + 3 * tiles] = std::min<size_t>(TILE_M, mine.size() - b); tiles++;
        }
        off += mine.size();
    }
    scratch[0] = tiles;
    const int XR = X_TOKEN ? TT : ITEMS;
    std::vector<__half> x((size_t)XR * K);
    for (size_t i = 0; i < x.size(); i++) x[i] = __float2half(((int)(hash((unsigned)i * 3 + 11) % 2001) - 1000) / 1000.0f);
    std::vector<unsigned char> bw, bw2; std::vector<__half> vw, vw2;
    make((size_t)E * N, 2, bw, vw); make((size_t)E * N, 3, bw2, vw2);
#if defined(Q4D_FMT) && Q4D_FMT == 161
    bw = compact(bw); bw2 = compact(bw2);
#endif
    __half* dx = upload(x);
    std::vector<unsigned char*> cw(COPIES), cw2(COPIES);
    for (int c = 0; c < COPIES; c++) { cw[c] = upload(bw); cw2[c] = DUAL ? upload(bw2) : nullptr; }
    unsigned* dscratch = upload(scratch);
    int* dids = upload(ids);
    size_t flushBytes = 256u << 20; void* flush; cudaMalloc(&flush, flushBytes);
    float* y; cudaMalloc(&y, (size_t)ITEMS * N * 4);
    cudaMemset(y, 0, (size_t)ITEMS * N * 4);
    Q4dParams p; p.x = (const unsigned char*)dx; p.w = cw[0];
#if DUAL
    p.w2 = cw2[0];
#endif
    p.scratch = dscratch; p.y = y; p.T = TT;
#ifdef TRACE
    unsigned long long* dtrace; size_t ntr = (size_t)8 * (MAXTILES * ((Q4D_TILES + CT - 1) / CT) + 4096);
    cudaMalloc(&dtrace, ntr * 8); cudaMemset(dtrace, 0, ntr * 8); p.trace = nullptr;
#endif
    dim3 grid((Q4D_TILES + CT - 1) / CT, MAXTILES);
    cudaFuncSetAttribute(gemm_q4z_moe_decode, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4D_DYN_BYTES);
#if defined(Q4D_WSP) && Q4D_WSP
    {
        // #2904: the persistent warp-specialized form runs the resident blocks (WSP_BLOCKS: per SM, else the occupancy).
        int perSm = 0, sms = 0;
        cudaFuncSetAttribute(gemm_q4z_moe_decode, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, gemm_q4z_moe_decode, Q4D_THREADS, Q4D_DYN_BYTES);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
#ifdef WSP_BLOCKS
        perSm = WSP_BLOCKS;
#endif
        grid = dim3(perSm * sms, 1);
        printf("  persistent grid %d (%d per SM)\n", perSm * sms, perSm);
    }
#endif
    gemm_q4z_moe_decode<<<grid, Q4D_THREADS, Q4D_DYN_BYTES>>>(p);
    cudaError_t err = cudaDeviceSynchronize();
    if (err) { printf("error %s\n", cudaGetErrorString(err)); return 1; }
    {
        __half *rw = upload(vw), *rw2 = upload(vw2);
        float* yr; cudaMalloc(&yr, (size_t)ITEMS * N * 4);
        ref<<<dim3((N + 127) / 128, ITEMS), 128>>>(dx, rw, rw2, dids, yr);
        cudaDeviceSynchronize();
        std::vector<float> a((size_t)ITEMS * N), b((size_t)ITEMS * N);
        cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), yr, b.size() * 4, cudaMemcpyDeviceToHost);
        double maxe = 0, maxv = 0;
        for (size_t i = 0; i < a.size(); i++) { maxe = fmax(maxe, fabs(a[i] - b[i])); maxv = fmax(maxv, fabs(b[i])); }
        unsigned yh = 2166136261u;
        for (size_t i = 0; i < a.size(); i++) { unsigned bits; memcpy(&bits, &a[i], 4); yh = (yh ^ bits) * 16777619u; }
        printf("  check: max err %.3g of max |y| %.3g, y hash %08x%s\n", maxe, maxv, yh, maxe > 1e-5 * maxv ? "  MISMATCH" : "");
        cudaFree(rw); cudaFree(rw2); cudaFree(yr);
    }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
#ifdef WARMUP
    for (int i = 0; i < WARMUP; i++) gemm_q4z_moe_decode<<<grid, Q4D_THREADS, Q4D_DYN_BYTES>>>(p);
    cudaDeviceSynchronize();
#endif
    float best = 1e9, sum = 0; int cnt = 0;
    for (int it = 0; it < ITERS; it++)
    {
        flushRead<<<328, 256>>>((const uint4*)flush, flushBytes / 16, (unsigned*)flush);
        cudaEventRecord(e0); gemm_q4z_moe_decode<<<grid, Q4D_THREADS, Q4D_DYN_BYTES>>>(p); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (it > 2) { best = fmin(best, ms); sum += ms; cnt++; }
    }
    float rot = 1e9;
    for (int rep = 0; rep < 6; rep++)
    {
        cudaEventRecord(e0);
        for (int c = 0; c < COPIES; c++)
        {
            Q4dParams q = p; q.w = cw[c];
#if DUAL
            q.w2 = cw2[c];
#endif
            gemm_q4z_moe_decode<<<grid, Q4D_THREADS, Q4D_DYN_BYTES>>>(q);
        }
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (rep > 0) rot = fmin(rot, ms / COPIES);
    }
#ifdef TRACE
    {
        if (!getenv("TRACE_WARM")) flushRead<<<328, 256>>>((const uint4*)flush, flushBytes / 16, (unsigned*)flush);
        else { gemm_q4z_moe_decode<<<grid, Q4D_THREADS, Q4D_DYN_BYTES>>>(p); }
        Q4dParams q = p; q.trace = dtrace; gemm_q4z_moe_decode<<<grid, Q4D_THREADS, Q4D_DYN_BYTES>>>(q); cudaDeviceSynchronize();
        std::vector<unsigned long long> tr(ntr); cudaMemcpy(tr.data(), dtrace, ntr * 8, cudaMemcpyDeviceToHost);
        FILE* f = fopen(getenv("TRACE_FILE") ? getenv("TRACE_FILE") : "trace.txt", "w");
        for (size_t i = 0; i < ntr / 8; i++) if (tr[8 * i]) { fprintf(f, "%zu", i); for (int k = 0; k < 8; k++) fprintf(f, " %llu", tr[8 * i + k]); fprintf(f, "\n"); }
        fclose(f);
    }
#endif
    double wbytes = (double)touched * EXPERT_BYTES * (DUAL ? 2 : 1);
#ifndef Q4D_FMT
#define Q4D_FMT 61
#endif
    printf("WS=%d FMT=%d TM=%d XNT=%d T=%3d items=%d tiles=%u touched=%u K=%d N=%d dual=%d NT=%d RF=%d KS=%d RT=%d SG=%d ST=%d smem=%d CT=%d: flushed min %.1f mean %.1f us, back to back %.1f us = %.0f GB/s\n",
        Q4D_WS * (1 + Q4D_WSP * 2 + (1 - Q4D_WSB) * 4), Q4D_FMT, TILE_M, Q4D_XNT, TT, ITEMS, tiles, touched, K, N, DUAL, Q4D_NT, Q4D_RF, Q4D_KS, Q4D_RT, Q4D_SG, Q4D_STAGES, Q4D_DYN_BYTES, CT, best * 1e3, sum / cnt * 1e3, rot * 1e3, wbytes / rot / 1e6);
}
