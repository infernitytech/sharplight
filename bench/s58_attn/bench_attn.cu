// Harness of attn_prefill_native.cu: random Q (f32) and f16 K / V cache, single sequence, n_past = NPAST, T = TQ query rows.
// Checks against a naive f32 reference kernel (NOREF=1: timing only) and times the kernel (minimum of REPS launches, L2 flushed before each).
// nvcc -O3 -arch=sm_120 -std=c++17 -DHQ=64 -DHKV=8 -DD=64 -DDV=64 -DTQ=2048 -DNPAST=0 -DWINDOW=0 -DHAS_SINKS=1 \
//   -DKFILE='"../../src/Sharplight.Shaders/Kernels/attn_prefill_native.cu"' bench_attn.cu -o b && ./b
// PAST=<n> in the environment overrides NPAST at run time (one build for a sweep of depths).
// Tail split of the hand-written kernel: add -DFN_TAIL=1 -DFN_SLOTS=<SM count> (one block per SM at head size 128).
// f16-accumulated P · V (#1548): -DFN_PV16=<16-key steps per chunk>. VSCALE=<x> in the environment: values in [-x, x] (default 1).
// f8e4m3 caches (#1962): -DFN_KVF8=2 -DFN_F8REG=1 -DFN_STAGES=3 (the lowering's form; random E4M3 codes below 4 in magnitude, the
// reference reads their exact values).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#ifndef MS
#define MS 0
#endif
#ifndef TQ
#define TQ 2048
#endif
#ifndef NPAST
#define NPAST 0
#endif
#ifndef REPS
#define REPS 20
#endif
#ifndef SCALE
#define SCALE 0.125f
#endif
#define QS1 D
#define QS0 (HQ * D)
#define RT_N_PAST 0
// MS=1: the multi-sequence paged form serving's prompt steps run (one run of TQ rows, pages of 16 rows in order).
#if MS
#define MULTI_SEQ 1
#define PAGED 1
#define PAGE_BS 16
#define PAGE_MB ((NPAST + TQ + 15) / 16)
#define SLOT_CTX (NPAST + TQ)
#endif
#include KFILE

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// One thread per (query row, head): plain f32 softmax over the visible keys.
__global__ void reference(const float* q, const __half* kc, const __half* vc, const float* sinks, float* o, unsigned T, unsigned nPast)
{
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * HQ) return;
    unsigned t = idx / HQ, h = idx % HQ, hk = h / (HQ / HKV);
    unsigned end = nPast + t + 1, beg = 0;
#if WINDOW
    beg = end > WINDOW ? end - WINDOW : 0;
#endif
    float qh[D];
    for (int d = 0; d < D; d++) qh[d] = __half2float(__float2half(q[(size_t)t * QS0 + h * QS1 + d] * SCALE));
    float m = -1e30f;
    for (unsigned j = beg; j < end; j++)
    {
        float s = 0;
        for (int d = 0; d < D; d++) s += qh[d] * __half2float(kc[((size_t)j * HKV + hk) * D + d]);
        m = fmaxf(m, s);
    }
#if HAS_SINKS
    m = fmaxf(m, sinks[h]);
#endif
    float acc[DV];
    for (int d = 0; d < DV; d++) acc[d] = 0;
    float l = 0;
    for (unsigned j = beg; j < end; j++)
    {
        float s = 0;
        for (int d = 0; d < D; d++) s += qh[d] * __half2float(kc[((size_t)j * HKV + hk) * D + d]);
        float pr = expf(s - m);
        l += pr;
        for (int d = 0; d < DV; d++) acc[d] += pr * __half2float(vc[((size_t)j * HKV + hk) * VRS + d]);
    }
#if HAS_SINKS
    l += expf(sinks[h] - m);
#endif
    for (int d = 0; d < DV; d++) o[((size_t)t * HQ + h) * DV + d] = acc[d] / l;
}

// E4M3 code -> value (bias 7, no infinities; the generator avoids the NaN codes).
[[maybe_unused]] static float e4m3(unsigned char b)
{
    int e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? m / 8.0f * ldexpf(1.0f, -6) : (1.0f + m / 8.0f) * ldexpf(1.0f, e - 7);
    return (b & 0x80) ? -v : v;
}

int main()
{
    const unsigned T = TQ, nPast = getenv("PAST") ? (unsigned)atoi(getenv("PAST")) : NPAST, ctx = nPast + T;
    std::vector<float> hq((size_t)T * HQ * D), hs(HQ);
    std::vector<__half> hk((size_t)ctx * HKV * D), hv((size_t)ctx * HKV * VRS);
    srand(1);
    auto rnd = [] { return (float)rand() / RAND_MAX * 2.0f - 1.0f; };
    for (auto& x : hq) x = rnd() * 3.0f;
    for (auto& x : hk) x = __float2half(rnd() * 3.0f);
    // VSCALE=<x>: value rows uniform in [-x, x] (default 1; #2456 checks large and small value scales of FN_PV16).
    const float vscale = getenv("VSCALE") ? (float)atof(getenv("VSCALE")) : 1.0f;
    for (auto& x : hv) x = __float2half(rnd() * vscale);
    for (auto& x : hs) x = rnd() * 4.0f;
#if FN_KVF8 == 2
    // Codes with exponent fields 0..8 (|v| < 4); the f16 copies hold their exact values for the reference.
    std::vector<unsigned char> bk(hk.size()), bv(hv.size());
    auto code = [] { return (unsigned char)((rand() & 0x80) | ((rand() % 9) << 3) | (rand() & 7)); };
    for (size_t i = 0; i < bk.size(); i++) { bk[i] = code(); hk[i] = __float2half(e4m3(bk[i])); }
    for (size_t i = 0; i < bv.size(); i++) { bv[i] = code(); hv[i] = __float2half(e4m3(bv[i])); }
#endif
    float *q, *o, *oref, *sinks;
    __half *kc, *vc;
    unsigned* rt;
    CK(cudaMalloc(&q, hq.size() * 4));
    CK(cudaMalloc(&o, (size_t)T * HQ * DV * 4));
    CK(cudaMalloc(&oref, (size_t)T * HQ * DV * 4));
    CK(cudaMalloc(&sinks, HQ * 4));
    CK(cudaMalloc(&kc, hk.size() * 2));
    CK(cudaMalloc(&vc, hv.size() * 2));
    CK(cudaMalloc(&rt, 16));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
#if FN_Q16
    // FN_Q16: the kernel reads Q · SCALE as f16 words (rope_qkv's Q_F16); the reference keeps the f32 rows.
    float* q16;
    {
        std::vector<__half> h16(hq.size());
        for (size_t i = 0; i < hq.size(); i++) h16[i] = __float2half(hq[i] * SCALE);
        CK(cudaMalloc(&q16, h16.size() * 2));
        CK(cudaMemcpy(q16, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice));
    }
#endif
    CK(cudaMemcpy(sinks, hs.data(), HQ * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(kc, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(vc, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(rt, &nPast, 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(o, 0, (size_t)T * HQ * DV * 4));

    FnParams p{};
#if FN_KVF8 == 2
    unsigned char *kc8, *vc8;
    CK(cudaMalloc(&kc8, bk.size()));
    CK(cudaMalloc(&vc8, bv.size()));
    CK(cudaMemcpy(kc8, bk.data(), bk.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(vc8, bv.data(), bv.size(), cudaMemcpyHostToDevice));
    p.q = q; p.kc = (const unsigned short*)kc8; p.vc = (const unsigned short*)vc8;
#else
    p.q = q; p.kc = (const unsigned short*)kc; p.vc = (const unsigned short*)vc;
#endif
    p.o = o; p.part = o; p.sinks = sinks; p.rt = rt;
    p.arrivals = (fn_u32*)o; p.T = T; p.row0 = 0;
#if FN_Q16
    p.q = q16;
#endif
#if FN_F4OUT
    // FN_F4OUT (timing only, NOREF=1): the FP4 rows into o's bytes, their group scales into ys.
    CK(cudaMalloc(&p.ys, (size_t)T * HQ * DV / 16 * 4));
#endif
#if FN_F8REG
    int shared = FN_TILE0 + 2 * FN_VT * 2 + (FN_DS == 2 ? FN_XCH * 4 : 0);
#elif FN_RAW
    int shared = FN_TILE0 + FN_STAGE * 2 + (FN_DS == 2 ? FN_XCH * 4 : 0);
#else
    int shared = FN_STAGES * FN_STAGE * 2 + (FN_DS == 2 ? FN_XCH * 4 : 0);
#endif
    CK(cudaFuncSetAttribute(attn_prefill_native, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    dim3 grid(HQ, (T + FN_BR - 1) / FN_BR, 1);
#if MS
    {
        int run[4] = {0, 0, (int)T, (int)nPast};
        std::vector<int> pages(PAGE_MB);
        for (int i = 0; i < PAGE_MB; i++) pages[i] = i;
        int *druns, *dpages;
        CK(cudaMalloc(&druns, 16));
        CK(cudaMalloc(&dpages, PAGE_MB * 4));
        CK(cudaMemcpy(druns, run, 16, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpages, pages.data(), PAGE_MB * 4, cudaMemcpyHostToDevice));
        p.runs = druns;
        p.seq = druns;
        p.pages = dpages;
        grid.y += 1;
    }
#endif
#if FN_TAIL
    // Tail split (FN_TAIL=1 -DFN_SLOTS=<SMs>): ceil(tiles / 2) extra grid rows, partial slots for up to twice that many pieces per head.
    {
        unsigned cap = (grid.y + 1) / 2;
        grid.y += cap;
        float* part;
        unsigned* arrivals;
        CK(cudaMalloc(&part, (size_t)2 * cap * HQ * FN_TAIL_SLOT * 4));
        CK(cudaMalloc(&arrivals, (size_t)cap * HQ * 4));
        CK(cudaMemset(arrivals, 0, (size_t)cap * HQ * 4));
        p.part = part;
        p.arrivals = arrivals;
    }
#endif
    attn_prefill_native<<<grid, FN_THREADS, shared>>>(p);
    CK(cudaGetLastError());
    // NOREF=1: timing only (the reference takes minutes at long contexts).
    bool checked = getenv("NOREF") == nullptr;
    if (checked)
    {
        reference<<<(T * HQ + 127) / 128, 128>>>(q, kc, vc, sinks, oref, T, nPast);
    }
    CK(cudaDeviceSynchronize());
    std::vector<float> a((size_t)T * HQ * DV), b(a.size());
    CK(cudaMemcpy(a.data(), o, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), oref, b.size() * 4, cudaMemcpyDeviceToHost));
    double maxErr = 0, sumErr = 0, maxBf = 0, sumBf = 0, maxH = 0, sumH = 0;
    for (size_t i = 0; checked && i < a.size(); i++)
    {
        double e = fabs(a[i] - b[i]);
        if (!(e <= 1e9)) e = 1e9;
        maxErr = fmax(maxErr, e);
        sumErr += e;
        // For scale: the reference rounded to bf16 (FlashInfer's / vLLM's output type) and to f16.
        unsigned u;
        memcpy(&u, &b[i], 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        float bf;
        memcpy(&bf, &u, 4);
        maxBf = fmax(maxBf, fabs(bf - b[i]));
        sumBf += fabs(bf - b[i]);
        float h = __half2float(__float2half(b[i]));
        maxH = fmax(maxH, fabs(h - b[i]));
        sumH += fabs(h - b[i]);
    }
    if (checked)
    {
        printf("reference rounded to bf16: max %.3g mean %.3g; to f16: max %.3g mean %.3g\n", maxBf, sumBf / a.size(), maxH, sumH / a.size());
    }

    void* flush;
    size_t flushBytes = 128u << 20;
    CK(cudaMalloc(&flush, flushBytes));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float best = 1e9;
    for (int r = 0; r < REPS; r++)
    {
        CK(cudaMemsetAsync(flush, r, flushBytes));
        cudaEventRecord(e0);
        attn_prefill_native<<<grid, FN_THREADS, shared>>>(p);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        best = fminf(best, ms);
    }
    // SUS=<n>: also the mean of n back-to-back launches (sustained clocks, as inside a model step).
    if (getenv("SUS"))
    {
        int n = atoi(getenv("SUS"));
        cudaEventRecord(e0);
        for (int r = 0; r < n; r++)
        {
            attn_prefill_native<<<grid, FN_THREADS, shared>>>(p);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        printf("sustained: %.3f ms per launch over %d launches\n", ms / n, n);
    }
    // FLOPs of the visible scores (Q·Kᵀ and P·V).
    double pairs = 0;
    for (unsigned t = 0; t < T; t++)
    {
        unsigned end = nPast + t + 1, beg = 0;
#if WINDOW
        beg = end > WINDOW ? end - WINDOW : 0;
#endif
        pairs += end - beg;
    }
    double flops = pairs * HQ * 2.0 * (D + DV);
    printf("HQ %d HKV %d D %d T %u nPast %u window %d warps %d mr %d stages %d tail %d pv16 %d: max err %.3g mean %.3g | %.3f ms %.1f TFLOPS\n", HQ, HKV, D, T, nPast, WINDOW,
           FN_WARPS, FN_MR, FN_STAGES, FN_TAIL, FN_PV16, maxErr, sumErr / a.size(), best, flops / best / 1e9);
    return 0;
}
