// standalone A/B harness: Slang PTX conv1d_tokens vs conv_tokens_native.cu
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include KERNEL_FILE

#define CK(x) do { auto e_ = (x); if (e_ != 0) { printf("err %d at %s:%d\n", (int)e_, __FILE__, __LINE__); exit(1);} } while(0)

struct SlangParams { void* x; void* w; void* state; void* y; void* bias; void* qk; void* runs; void* snaps; void* arrivals; unsigned T; unsigned U; };

static unsigned short f2bf(float f){ unsigned b; memcpy(&b,&f,4); return (unsigned short)((b + 0x7FFF + ((b>>16)&1))>>16); }

int main(int argc, char** argv)
{
    const char* ptxPath = argv[1];
    int T = atoi(argv[2]); int nruns = atoi(argv[3]); int fresh = atoi(argv[4]);
    int reps = argc > 5 ? atoi(argv[5]) : 200;
    CK(cudaFree(0));
    std::ifstream f(ptxPath); std::stringstream ss; ss << f.rdbuf(); std::string ptx = ss.str();
    CUmodule mod; CK(cuModuleLoadData(&mod, ptx.c_str()));
    CUfunction fn; CK(cuModuleGetFunction(&fn, mod, "conv1d_tokens"));
    const int S = 64;
    size_t xBytes = (size_t)T * C * 2;
    std::vector<unsigned short> hx((size_t)T * C);
    srand(1);
    for (auto& v : hx) v = f2bf((rand() / (float)RAND_MAX - 0.5f) * 4.0f);
    std::vector<float> hw((size_t)C * KS), hs((size_t)S * (KS - 1) * C);
    for (auto& v : hw) v = (rand() / (float)RAND_MAX - 0.5f);
    for (auto& v : hs) v = (rand() / (float)RAND_MAX - 0.5f) * 2;
    std::vector<int> hr(nruns * 4);
    int per = T / nruns;
    for (int u = 0; u < nruns; u++) { hr[u*4] = (u * 7) % S; hr[u*4+1] = u * per; hr[u*4+2] = u == nruns - 1 ? T - u * per : per; hr[u*4+3] = fresh ? 0 : 100; }
    void *dx, *dw, *ds, *dy1, *dy2, *dq1, *dq2, *dr, *dsn, *da;
    size_t qkBytes = (size_t)PARTS * 2 * SROWS * HK * DK * 2;
    CK(cudaMalloc(&dx, xBytes)); CK(cudaMalloc(&dw, hw.size()*4)); CK(cudaMalloc(&ds, hs.size()*4));
    CK(cudaMalloc(&dy1, (size_t)T*C*4)); CK(cudaMalloc(&dy2, (size_t)T*C*4));
    CK(cudaMalloc(&dq1, qkBytes)); CK(cudaMalloc(&dq2, qkBytes));
    CK(cudaMalloc(&dr, 64*4*4 + nruns*16)); CK(cudaMalloc(&dsn, 4096)); CK(cudaMalloc(&da, 1<<20));
    CK(cudaMemset(dsn, 0, 4096)); CK(cudaMemset(da, 0, 1<<20));
    CK(cudaMemcpy(dx, hx.data(), xBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), hw.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs.data(), hs.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dr, hr.data(), hr.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dy1, 0xFF, (size_t)T*C*4)); CK(cudaMemset(dy2, 0xFF, (size_t)T*C*4));
    CK(cudaMemset(dq1, 0x7F, qkBytes)); CK(cudaMemset(dq2, 0x7F, qkBytes));
    SlangParams sp{dx, dw, ds, dy1, dy1, dq1, dr, dsn, da, (unsigned)T, (unsigned)nruns};
    CtnParams np{}; np.x = (const float*)dx; np.w = (const float*)dw; np.state = (ctn_state_t*)ds; np.y = (float*)dy2; np.bias = (const float*)dy2; np.qk = (ctn_u16*)dq2;
#if MULTI_SEQ
    np.runs = (const int*)dr; np.U = nruns;
#endif
    np.snaps = (const int*)dsn; np.arrivals = (ctn_u32*)da; np.T = T;
    void* sargs[] = { &sp };
    unsigned gy = (T + 64 + 7) / 8;
    auto slang = [&]() { CK(cuLaunchKernel(fn, C / 128, gy, 1, 128, 1, 1, 0, 0, sargs, 0)); };
    dim3 ng((C + 127) / 128, (T + 64 + CTN_WARPS * CTN_TOK - 1) / (CTN_WARPS * CTN_TOK));
    auto native = [&]() { conv_tokens_native<<<ng, CTN_WARPS * 32>>>(np); };
    slang(); native(); CK(cudaDeviceSynchronize());
    // compare
    std::vector<float> y1((size_t)T*C), y2((size_t)T*C);
    CK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y2.data(), dy2, y2.size()*4, cudaMemcpyDeviceToHost));
    size_t ydiff = 0; double ymax = 0;
    for (size_t i = 0; i < y1.size(); i++) { if (memcmp(&y1[i], &y2[i], 4)) { ydiff++; double d = fabs(y1[i]-y2[i]); if (d > ymax || std::isnan(d)) ymax = d; } }
    std::vector<__half> q1(qkBytes/2), q2(qkBytes/2);
    CK(cudaMemcpy(q1.data(), dq1, qkBytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(q2.data(), dq2, qkBytes, cudaMemcpyDeviceToHost));
    size_t qdiff = 0, qbig = 0; double qmax = 0;
    for (size_t i = 0; i < q1.size(); i++) { float a = __half2float(q1[i]), b = __half2float(q2[i]); unsigned short ua, ub; memcpy(&ua,&q1[i],2); memcpy(&ub,&q2[i],2); if (ua != ub) { qdiff++; double d = fabs(a-b); if (d > qmax || std::isnan(d)) qmax = d; if (abs((int)ua-(int)ub) > 1) qbig++; } }
    printf("T=%d runs=%d fresh=%d: y differs %zu (max %.3g), planes differ %zu (>1ulp %zu, max %.3g)\n", T, nruns, fresh, ydiff, ymax, qdiff, qbig, qmax);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int round = 0; round < 3; round++) {
        float ms;
        cudaEventRecord(e0); for (int r = 0; r < reps; r++) slang(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1);
        printf("  slang  %.1f us", ms * 1000 / reps);
        cudaEventRecord(e0); for (int r = 0; r < reps; r++) native(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1);
        printf("  native %.1f us\n", ms * 1000 / reps);
    }
    CK(cudaGetLastError());
    return 0;
}
