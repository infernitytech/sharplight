// Harness of the expert-grouped int8 form of gemm_mmq_native.cu (MQN_MOE, #1455) against gemm_moe_native.cu (NM_FMT 62) on
// Q4Z_G128 experts: random weights, x and uniform routing (each token picks S distinct experts), the routing scratch of moe_route
// (tiles of TILE rows per expert), q8_1 rows of x for the int8 form and expert-sorted f16 rows for gemm_moe_native. Checks sampled
// outputs of both against a double-precision CPU reference (on the q8_1-quantized x for the int8 form, exact up to f32 rounding;
// on the f32 x for both, the quantization error) and times both (minimum of REPS launches, L2 flushed before each).
//
//   export PATH=~/.venvs/cuda132/bin:$PATH
//   nvcc -O3 -gencode arch=compute_89,code=sm_89 -std=c++17 -DDUAL=1 -DK=2048 -DN=768 -DTT=2048 bench_moe_int8.cu -o b && ./b
//   nvcc ... -DDUAL=0 -DK=768 -DN=2048 ...   (the down projection: x per item)
// -DTILE=64 (routing tile rows = MQN_BM = NM_BM), -DE=128 -DS=8; -DY8=1 (dual): the q8_1 rows per item too, checked byte for byte against
// quantize_q8_1's arithmetic on the f32 rows; -DY8=2: the q8_1 rows only (timing). -DMQN_WPAIR=2 -DMQN_RWN=4: the step-pair weight
// copies (#2405; "int8 hash" must equal the ring's without them).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#ifndef TT
#define TT 2048
#endif
#ifndef E
#define E 128
#endif
#ifndef S
#define S 8
#endif
#ifndef TILE
#define TILE 64
#endif
#ifndef REPS
#define REPS 20
#endif
#ifndef DUAL
#define DUAL 1
#endif
#ifndef Y8
#define Y8 0
#endif
#define MAXTILES ((TT * S) / 16 + E)
#define ROW_BYTES ((unsigned long long)(K / 128) * 68)
#define EXPERT_BYTES ((unsigned long long)N * ROW_BYTES)
#define Y_STRIDE N
#define NM_EPI2(m0, m1, e, n) ((m0) / (1.0f + __expf(-(m0))) * (m1))

// The int8 form.
#define MQN_FMT 62
#define MQN_MOE 1
#define MQN_BM TILE
#define MQN_DUAL DUAL
#define MQN_Y8 Y8
#if DUAL
#define MQN_X_DIV S
#else
#define MQN_X_DIV 1
#endif
#include "../../src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu"

// gemm_moe_native (the f16 form) as the lowering configures it for Q4Z_G128 at 64-row tiles.
#define NM_FMT 62
#define NM_BM TILE
#define NM_BN 128
#define NM_WM 1
#define NM_WN 8
#define NM_STAGES 4
#define NM_MINB 2
#define NM_TABLE 0
#include "../../src/Sharplight.Shaders/Kernels/gemm_moe_native.cu"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static float h2f(unsigned short h) { __half_raw r; r.x = h; return __half2float(__half(r)); }
static unsigned short f2h(float f) { __half h = __float2half_rn(f); return ((__half_raw)h).x; }

// Weight value k of row n of matrix m (0 / 1) of expert e.
static double wval(const std::vector<unsigned char>& w, int e, int n, int k)
{
    const unsigned char* b = w.data() + (size_t)e * EXPERT_BYTES + (size_t)n * ROW_BYTES + (size_t)(k / 128) * 68;
    unsigned short d, z;
    memcpy(&d, b, 2);
    memcpy(&z, b + 2, 2);
    int kk = k % 128, run = kk / 32, l = kk % 32;
    unsigned char byte = b[4 + run * 16 + (l % 16)];
    int q = l < 16 ? (byte & 15) : (byte >> 4);
    return ((double)q - h2f(z)) * h2f(d);
}

int main()
{
    std::mt19937 rng(1455);
    std::uniform_int_distribution<int> byte(0, 255), code(0, 15);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int mats = DUAL ? 2 : 1;
    const int rowsX = DUAL ? TT : TT * S;   // x per token (gate / up) or per item (down)

    std::vector<unsigned char> w[2];
    for (int m = 0; m < mats; m++)
    {
        w[m].resize((size_t)E * EXPERT_BYTES);
        for (size_t blk = 0; blk < w[m].size() / 68; blk++)
        {
            unsigned char* b = w[m].data() + blk * 68;
            unsigned short d = f2h(0.002f + 0.002f * (byte(rng) / 255.0f)), z = f2h((float)code(rng));
            memcpy(b, &d, 2);
            memcpy(b + 2, &z, 2);
            for (int i = 4; i < 68; i++)
            {
                b[i] = (unsigned char)byte(rng);
            }
        }
    }

    std::vector<float> x((size_t)rowsX * K);
    for (auto& v : x)
    {
        v = normal(rng);
    }

    // q8_1 rows (quantize_q8_1): [K int8][K / 32 float2 (d, d * sum q)].
    const size_t qrow = (size_t)K + K / 4;
    std::vector<unsigned char> xq((size_t)rowsX * qrow);
    std::vector<float> xdq((size_t)rowsX * K);
    for (int r = 0; r < rowsX; r++)
    {
        for (int bk = 0; bk < K / 32; bk++)
        {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++)
            {
                amax = fmaxf(amax, fabsf(x[(size_t)r * K + bk * 32 + i]));
            }
            float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
            int sum = 0;
            for (int i = 0; i < 32; i++)
            {
                float sv = x[(size_t)r * K + bk * 32 + i] * id;
                int q = (int)truncf(sv + copysignf(0.5f, sv));
                sum += q;
                xq[(size_t)r * qrow + bk * 32 + i] = (unsigned char)(signed char)q;
                xdq[(size_t)r * K + bk * 32 + i] = (float)q * d;
            }
            float2 ds = make_float2(d, d * (float)sum);
            memcpy(xq.data() + (size_t)r * qrow + K + bk * 8, &ds, 8);
        }
    }

    // Uniform routing, then moe_route's scratch.
    std::vector<int> ids((size_t)TT * S);
    for (int t = 0; t < TT; t++)
    {
        std::vector<int> pick(E);
        for (int e = 0; e < E; e++)
        {
            pick[e] = e;
        }
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int s = 0; s < S; s++)
        {
            ids[(size_t)t * S + s] = pick[s];
        }
    }
    std::vector<std::vector<unsigned>> per(E);
    for (unsigned item = 0; item < (unsigned)(TT * S); item++)
    {
        per[ids[item]].push_back(item);
    }
    std::vector<unsigned> scratch(1 + 3 * MAXTILES + TT * S);
    unsigned tiles = 0, o = 0;
    for (int e = 0; e < E; e++)
    {
        for (size_t i = 0; i < per[e].size(); i += TILE)
        {
            scratch[1 + 3 * tiles] = e;
            scratch[2 + 3 * tiles] = o + (unsigned)i;
            scratch[3 + 3 * tiles] = (unsigned)std::min<size_t>(TILE, per[e].size() - i);
            tiles++;
        }
        for (unsigned item : per[e])
        {
            scratch[1 + 3 * MAXTILES + o++] = item;
        }
    }
    scratch[0] = tiles;
    printf("T %d, E %d, S %d, K %d, N %d, %s: %u routing tiles of %d rows\n", TT, E, S, K, N, DUAL ? "dual" : "single", tiles, TILE);

    // Expert-sorted f16 rows for gemm_moe_native.
    std::vector<unsigned short> x16((size_t)TT * S * K);
    for (unsigned p = 0; p < (unsigned)(TT * S); p++)
    {
        unsigned item = scratch[1 + 3 * MAXTILES + p], row = DUAL ? item / S : item;
        for (int k = 0; k < K; k++)
        {
            x16[(size_t)p * K + k] = f2h(x[(size_t)row * K + k]);
        }
    }

    unsigned char *dw[2] = {}, *dxq, *dx16, *dy8 = nullptr;
    unsigned* dscr;
    float *dy, *dy2;
    for (int m = 0; m < mats; m++)
    {
        CK(cudaMalloc(&dw[m], w[m].size()));
        CK(cudaMemcpy(dw[m], w[m].data(), w[m].size(), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&dxq, xq.size()));
    CK(cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dx16, x16.size() * 2));
    CK(cudaMemcpy(dx16, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dscr, scratch.size() * 4));
    CK(cudaMemcpy(dscr, scratch.data(), scratch.size() * 4, cudaMemcpyHostToDevice));
    const size_t ySize = (size_t)TT * S * N;
    CK(cudaMalloc(&dy, ySize * 4));
    CK(cudaMalloc(&dy2, ySize * 4));
    CK(cudaMemset(dy, 0, ySize * 4));
    CK(cudaMemset(dy2, 0, ySize * 4));
#if Y8
    CK(cudaMalloc(&dy8, (size_t)TT * S * (N + N / 4)));
#endif
    void* flush;
    const size_t flushBytes = 256ull << 20;
    CK(cudaMalloc(&flush, flushBytes));

    MqnParams mp = {};
    mp.x = dxq;
    mp.w = dw[0];
#if DUAL
    mp.w_1 = dw[1];
#endif
    mp.scratch = dscr;
    mp.y = dy;
#if Y8
    mp.y8 = dy8;
#endif
    mp.T = TT;
    NmParams np = {};
    np.x = dx16;
    np.w = dw[0];
#if DUAL
    np.w2 = dw[1];
#endif
    np.scratch = dscr;
    np.y = dy2;
    np.T = TT;

    const int mqSmem = MQN_SMEM_BYTES;
    CK(cudaFuncSetAttribute(gemm_mmq_native, cudaFuncAttributeMaxDynamicSharedMemorySize, mqSmem));
    const int nmSmem = NM_STAGES * NM_STAGE_BYTES + NM_H_BYTES;
    CK(cudaFuncSetAttribute(gemm_moe_native, cudaFuncAttributeMaxDynamicSharedMemorySize, nmSmem));
    const int outs = DUAL ? N : N;
    dim3 mqGrid((DUAL ? 2 * N : N) / MQN_BN, tiles), nmGrid((outs + NM_BOUT - 1) / NM_BOUT, tiles);
    int occMq = 0, occNm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occMq, gemm_mmq_native, MQN_THREADS, mqSmem));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occNm, gemm_moe_native, NM_THREADS, nmSmem));
    printf("int8: grid %u x %u, %d B shared, %d blocks per SM; f16: grid %u x %u, %d B shared, %d blocks per SM\n", mqGrid.x, mqGrid.y, mqSmem, occMq,
           nmGrid.x, nmGrid.y, nmSmem, occNm);

    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto timeIt = [&](auto launch) {
        for (int i = 0; i < 30; i++)
        {
            launch();
        }
        float best = 1e9f;
        for (int r = 0; r < REPS; r++)
        {
            CK(cudaMemsetAsync(flush, r, flushBytes));
            CK(cudaEventRecord(a));
            launch();
            CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b));
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            best = fminf(best, ms);
        }
        CK(cudaGetLastError());
        return best * 1000.0f;
    };
    float tMq = timeIt([&] { gemm_mmq_native<<<mqGrid, MQN_THREADS, mqSmem>>>(mp); });
    float tNm = timeIt([&] { gemm_moe_native<<<nmGrid, NM_THREADS, nmSmem>>>(np); });
    double flops = 2.0 * TT * S * (double)K * N * mats;
    printf("int8 (gemm_mmq_native MQN_MOE): %.1f us (%.0f TOPS); f16 (gemm_moe_native): %.1f us (%.0f TFLOPS); ratio %.2f\n", tMq, flops / tMq * 1e-6,
           tNm, flops / tNm * 1e-6, tNm / tMq);

#if Y8 == 1
    {
        // The q8_1 rows of every item against quantize_q8_1 on the stored f32 rows (d = amax / 127, q = round half away from zero).
        std::vector<float> yf(ySize);
        std::vector<unsigned char> q8((size_t)TT * S * (N + N / 4));
        CK(cudaMemcpy(yf.data(), dy, ySize * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(q8.data(), dy8, q8.size(), cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t item = 0; item < (size_t)TT * S; item++)
        {
            const float* v = yf.data() + item * N;
            const unsigned char* row = q8.data() + item * (N + N / 4);
            for (int bk = 0; bk < N / 32; bk++)
            {
                float amax = 0.0f;
                for (int i = 0; i < 32; i++)
                {
                    amax = fmaxf(amax, fabsf(v[bk * 32 + i]));
                }
                float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
                int sum = 0;
                for (int i = 0; i < 32; i++)
                {
                    float sv = v[bk * 32 + i] * id;
                    int q = (int)truncf(sv + copysignf(0.5f, sv));
                    sum += q;
                    bad += (signed char)row[bk * 32 + i] != q;
                }
                float2 ds;
                memcpy(&ds, row + N + bk * 8, 8);
                bad += ds.x != d || ds.y != d * (float)sum;
            }
        }
        printf("q8_1 rows: %zu mismatches\n", bad);
        return bad == 0 ? 0 : 1;
    }
#elif !Y8
    std::vector<float> y(ySize), y2(ySize);
    CK(cudaMemcpy(y.data(), dy, ySize * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y2.data(), dy2, ySize * 4, cudaMemcpyDeviceToHost));
    // Sampled outputs against double references: on the q8_1 x (the int8 form's own inputs) and on the f32 x.
    double maxQ = 0, maxF = 0, maxF16 = 0, scale = 0;
    std::uniform_int_distribution<int> pickItem(0, TT * S - 1), pickN(0, N - 1);
    for (int smp = 0; smp < 3000; smp++)
    {
        int item = pickItem(rng), n = pickN(rng), e = ids[item], row = DUAL ? item / S : item;
        double rq[2] = {0, 0}, rf[2] = {0, 0};
        for (int m = 0; m < mats; m++)
        {
            for (int k = 0; k < K; k++)
            {
                double wv = wval(w[m], e, n, k);
                rq[m] += wv * xdq[(size_t)row * K + k];
                rf[m] += wv * x[(size_t)row * K + k];
            }
        }
        double refQ = DUAL ? rq[0] / (1.0 + exp(-rq[0])) * rq[1] : rq[0];
        double refF = DUAL ? rf[0] / (1.0 + exp(-rf[0])) * rf[1] : rf[0];
        double got = y[(size_t)item * N + n], got16 = y2[(size_t)item * N + n];
        maxQ = fmax(maxQ, fabs(got - refQ));
        maxF = fmax(maxF, fabs(got - refF));
        maxF16 = fmax(maxF16, fabs(got16 - refF));
        scale = fmax(scale, fabs(refF));
    }
    printf("max |error| / max |y|: int8 vs q8_1 reference %.2e, int8 vs f32 reference %.2e, f16 form vs f32 reference %.2e (max |y| %.3g)\n",
           maxQ / scale, maxF / scale, maxF16 / scale, scale);
    // Bitwise fingerprint of the int8 form's output (#2405: the step-pair copies, MQN_WPAIR, must not change it).
    unsigned long long hash = 1469598103934665603ull;
    for (size_t i = 0; i < ySize; i++)
    {
        unsigned u;
        memcpy(&u, &y[i], 4);
        hash = (hash ^ u) * 1099511628211ull;
    }
    printf("int8 hash %016llx\n", hash);
    bool ok = maxQ / scale < 1e-4;
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
#else
    return 0;
#endif
}
