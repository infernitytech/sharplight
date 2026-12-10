// Harness: prep (delta_chunk_prep_native) + rows (ROWS_FILE) on Qwen3.8-27B shapes. usage: hrows T nruns reps outfile
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include PREP_FILE
#include ROWS_FILE
#define CK(x) do { auto e_ = (x); if (e_ != 0) { printf("err %d at %s:%d\n", (int)e_, __FILE__, __LINE__); exit(1);} } while(0)
#ifndef ROWS_SMEM
#define ROWS_SMEM 49920
#endif
#ifndef ROWS_THREADS
#define ROWS_THREADS (DCR_WARPS * 32)
#endif
#ifndef ROWS_GRID_Y
#define ROWS_GRID_Y (DV / DCR_ROWS)
#endif
int main(int argc, char** argv)
{
    int T = atoi(argv[1]), nruns = atoi(argv[2]), reps = atoi(argv[3]); const char* out = argc > 4 ? argv[4] : nullptr;
    CK(cudaFree(0));
    srand(3);
    size_t qkN = (size_t)2 * SROWS * HK * DK; std::vector<__half> hqk(qkN);
    for (size_t r = 0; r < (size_t)2 * SROWS * HK; r++) { float v[DK]; double n = 0; for (int i = 0; i < DK; i++) { v[i] = rand()/(float)RAND_MAX - 0.5f; n += v[i]*v[i]; } for (int i = 0; i < DK; i++) hqk[r*DK+i] = __float2half(v[i] / sqrt(n)); }
    std::vector<float> hg((size_t)T * HV), hb((size_t)T * HV), hv((size_t)T * VS0);
    for (auto& x : hg) x = -(rand()/(float)RAND_MAX) * 0.3f;
    for (auto& x : hb) x = rand()/(float)RAND_MAX;
    for (auto& x : hv) x = rand()/(float)RAND_MAX - 0.5f;
    std::vector<int> hr(nruns*4), hs(nruns*2, 0); int per = T / nruns;
    for (int u = 0; u < nruns; u++) { hr[u*4] = u; hr[u*4+1] = u*per; hr[u*4+2] = u == nruns-1 ? T - u*per : per; hr[u*4+3] = 0; hs[u*2] = getenv("SNAPK") ? atoi(getenv("SNAPK")) : 0; hs[u*2+1] = 0; }
    void *dqk, *dg, *db, *dr, *ds, *dtp, *dgc, *dv, *dst, *dout;
    size_t tpN = (size_t)2 * SROWS * HV * 64, stN = (size_t)nruns * HV * DV * DK, oN = (size_t)T * HV * DV;
    CK(cudaMalloc(&dqk, qkN*2)); CK(cudaMalloc(&dg, hg.size()*4)); CK(cudaMalloc(&db, hb.size()*4)); CK(cudaMalloc(&dr, hr.size()*4)); CK(cudaMalloc(&ds, hs.size()*4));
    CK(cudaMalloc(&dtp, tpN*2)); CK(cudaMalloc(&dgc, (size_t)SROWS*HV*4)); CK(cudaMalloc(&dv, hv.size()*4)); CK(cudaMalloc(&dst, stN*4)); CK(cudaMalloc(&dout, oN*4));
    CK(cudaMemcpy(dqk, hqk.data(), qkN*2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dg, hg.data(), hg.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, hb.data(), hb.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dr, hr.data(), hr.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds, hs.data(), hs.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dtp, 0, tpN*2)); CK(cudaMemset(dgc, 0, (size_t)SROWS*HV*4)); CK(cudaMemset(dst, 0, stN*4)); CK(cudaMemset(dout, 0, oN*4));
    DcpParams np{}; np.g = (const float*)dg; np.beta = (const float*)db; np.qk = (const dcp_u16*)dqk; np.tp = (dcp_u16*)dtp; np.gc = (float*)dgc; np.runs = (const int*)dr; np.snaps = (const int*)ds; np.T = T;
    DcrParams rp{}; rp.v = (const float*)dv; rp.state = (dcr_state*)dst; rp.o = (float*)dout; rp.qk = (const unsigned short*)dqk; rp.tp = (const unsigned short*)dtp; rp.gc = (const float*)dgc;
    rp.g = (const float*)dg; rp.beta = (const float*)db;
    rp.runs = (const int*)dr; rp.snaps = (const int*)ds; rp.T = T;
    unsigned gy = (per + 63) / 64 + 1;
    dim3 ng(HV / PREP_HPW, gy, nruns);
    CK(cudaFuncSetAttribute(delta_chunk_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, ROWS_SMEM));
    auto prep = [&]() { delta_chunk_prep_native<<<ng, 128>>>(np); };
    auto rows = [&]() { delta_chunk_rows<<<dim3(HV, ROWS_GRID_Y, nruns), ROWS_THREADS, ROWS_SMEM>>>(rp); };
    prep(); rows(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
    if (out) { std::vector<unsigned short> o(oN); CK(cudaMemcpy(o.data(), dout, oN*2, cudaMemcpyDeviceToHost)); std::vector<float> s(stN); CK(cudaMemcpy(s.data(), dst, stN*4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(out, "wb"); fwrite(o.data(), 2, oN, f); fwrite(s.data(), 4, stN, f); fclose(f); }
    cudaEvent_t e[4]; for (auto& x : e) cudaEventCreate(&x);
    std::vector<float> tp_, tr_;
    for (int r = 0; r < reps; r++) { cudaEventRecord(e[0]); prep(); cudaEventRecord(e[1]); rows(); cudaEventRecord(e[2]); cudaEventSynchronize(e[2]); float a, b; cudaEventElapsedTime(&a, e[0], e[1]); cudaEventElapsedTime(&b, e[1], e[2]); tp_.push_back(a*1000); tr_.push_back(b*1000); }
    std::sort(tp_.begin(), tp_.end()); std::sort(tr_.begin(), tr_.end());
    printf("T=%d runs=%d prep min %.1f med %.1f | rows min %.1f med %.1f\n", T, nruns, tp_[0], tp_[reps/2], tr_[0], tr_[reps/2]);
    return 0;
}
