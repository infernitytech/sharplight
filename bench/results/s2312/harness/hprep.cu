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
struct SP { void *q,*k,*v,*g,*beta,*state,*o,*qk,*tp,*gc,*seg,*runs,*snaps; unsigned T; };
int main(int argc, char** argv)
{
    const char* ptxPath = argv[1]; int T = atoi(argv[2]); int nruns = atoi(argv[3]); int reps = argc > 4 ? atoi(argv[4]) : 200; int snapk = argc > 5 ? atoi(argv[5]) : 0;
    CK(cudaFree(0));
    std::ifstream f(ptxPath); std::stringstream ss; ss << f.rdbuf(); std::string ptx = ss.str();
    CUmodule mod; CK(cuModuleLoadData(&mod, ptx.c_str())); CUfunction fn; CK(cuModuleGetFunction(&fn, mod, "delta_chunk_prep"));
    CK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 53760));
    srand(3);
    size_t qkN = (size_t)2 * SROWS * HK * DK; std::vector<__half> hqk(qkN);
    for (size_t r = 0; r < (size_t)2 * SROWS * HK; r++) { float v[DK]; double n = 0; for (int i = 0; i < DK; i++) { v[i] = rand()/(float)RAND_MAX - 0.5f; n += v[i]*v[i]; } for (int i = 0; i < DK; i++) hqk[r*DK+i] = __float2half(v[i] / sqrt(n)); }
    std::vector<float> hg((size_t)T * HV), hb((size_t)T * HV);
    for (auto& x : hg) x = -(rand()/(float)RAND_MAX) * 0.3f;
    for (auto& x : hb) x = rand()/(float)RAND_MAX;
    std::vector<int> hr(nruns*4), hs(nruns*2, 0); int per = T / nruns;
    for (int u = 0; u < nruns; u++) { hr[u*4] = u; hr[u*4+1] = u*per; hr[u*4+2] = u == nruns-1 ? T - u*per : per; hr[u*4+3] = 0; hs[u*2] = snapk; hs[u*2+1] = 0; }
    void *dqk, *dg, *db, *dr, *ds, *dtp1, *dtp2, *dgc1, *dgc2;
    size_t tpN = (size_t)2 * SROWS * HV * 64;
    CK(cudaMalloc(&dqk, qkN*2)); CK(cudaMalloc(&dg, hg.size()*4)); CK(cudaMalloc(&db, hb.size()*4)); CK(cudaMalloc(&dr, hr.size()*4)); CK(cudaMalloc(&ds, hs.size()*4));
    CK(cudaMalloc(&dtp1, tpN*2)); CK(cudaMalloc(&dtp2, tpN*2)); CK(cudaMalloc(&dgc1, (size_t)SROWS*HV*4)); CK(cudaMalloc(&dgc2, (size_t)SROWS*HV*4));
    CK(cudaMemcpy(dqk, hqk.data(), qkN*2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dg, hg.data(), hg.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, hb.data(), hb.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dr, hr.data(), hr.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds, hs.data(), hs.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dtp1, 0x55, tpN*2)); CK(cudaMemset(dtp2, 0x55, tpN*2)); CK(cudaMemset(dgc1, 0, (size_t)SROWS*HV*4)); CK(cudaMemset(dgc2, 0, (size_t)SROWS*HV*4));
    SP sp{0,0,0,dg,db,0,0,dqk,dtp1,dgc1,0,dr,ds,(unsigned)T};
    DcpParams np{}; np.g = (const float*)dg; np.beta = (const float*)db; np.qk = (const dcp_u16*)dqk; np.tp = (dcp_u16*)dtp2; np.gc = (float*)dgc2; np.runs = (const int*)dr; np.snaps = (const int*)ds; np.T = T;
    void* sargs[] = { &sp };
    unsigned gy = (per + 63) / 64 + 1;
    auto slang = [&]() { CK(cuLaunchKernel(fn, HV / 3, gy, nruns, 256, 1, 1, 53760, 0, sargs, 0)); };
    dim3 ng(HV / PREP_HPW, gy, nruns);
    auto native = [&]() { delta_chunk_prep_native<<<ng, 128>>>(np); };
    slang(); native(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    std::vector<__half> t1(tpN), t2(tpN); CK(cudaMemcpy(t1.data(), dtp1, tpN*2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(t2.data(), dtp2, tpN*2, cudaMemcpyDeviceToHost));
    std::vector<float> g1((size_t)SROWS*HV), g2((size_t)SROWS*HV); CK(cudaMemcpy(g1.data(), dgc1, g1.size()*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g2.data(), dgc2, g2.size()*4, cudaMemcpyDeviceToHost));
    double gmax = 0; for (size_t i = 0; i < g1.size(); i++) gmax = fmax(gmax, fabs(g1[i]-g2[i]));
    for (int w = 0; w < 2; w++) { size_t base = (size_t)w * SROWS * HV * 64, n = (size_t)SROWS*HV*64; size_t diff = 0, big = 0, unwritten = 0; double mx = 0, ref = 0;
      for (size_t i = 0; i < n; i++) { unsigned short a, b; memcpy(&a, &t1[base+i], 2); memcpy(&b, &t2[base+i], 2); if (a != b) { if (a == 0x5555 || b == 0x5555) { unwritten++; continue; } diff++; double d = fabs(__half2float(t1[base+i]) - __half2float(t2[base+i])); mx = fmax(mx, d); if (abs((int)a - (int)b) > 2) big++; } ref = fmax(ref, fabs(__half2float(t1[base+i]))); }
      printf("%s: differ %zu (>2ulp %zu, max abs %.3g, max |ref| %.3g), written by one only %zu\n", w ? "P " : "Tb", diff, big, mx, ref, unwritten); }
    printf("gc max abs diff %.3g\n", gmax);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int round = 0; round < 3; round++) { float ms;
        cudaEventRecord(e0); for (int r = 0; r < reps; r++) slang(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); printf("  slang %.1f us", ms*1000/reps);
        cudaEventRecord(e0); for (int r = 0; r < reps; r++) native(); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1); printf("  native %.1f us\n", ms*1000/reps); }
    return 0;
}
