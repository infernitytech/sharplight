// Times one dumped topk kernel (PTX from SHARPLIGHT_DUMP_KERNELS=dir, the .cu.txt file) on a single row and checks it against the
// reference indices of extract_rows.py. Build: nvcc -O2 -o ptx_bench ptx_bench.cpp -lcuda (#435, benchmarks §232).
// usage: h <ptx> <entry> <row.bin> <ref.bin> <len> <k> <threads>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <fstream>
#include <sstream>
#define CK(x) do { CUresult r = (x); if (r) { const char* s; cuGetErrorString(r, &s); printf("%s: %s\n", #x, s); exit(1); } } while (0)
int main(int argc, char** argv) {
  std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf(); std::string ptx = ss.str();
  int len = atoi(argv[5]), k = atoi(argv[6]), threads = atoi(argv[7]);
  std::vector<float> x(len); std::vector<int> ref(k);
  FILE* fx = fopen(argv[3], "rb"); fread(x.data(), 4, len, fx); fclose(fx);
  FILE* fr = fopen(argv[4], "rb"); fread(ref.data(), 4, k, fr); fclose(fr);
  CK(cuInit(0)); CUdevice d; CK(cuDeviceGet(&d, 0)); CUcontext c; CK(cuCtxCreate(&c, NULL, 0, d));
  CUmodule m; CK(cuModuleLoadData(&m, ptx.c_str())); CUfunction fn; CK(cuModuleGetFunction(&fn, m, argv[2]));
  CUdeviceptr dx, dv, di; CK(cuMemAlloc(&dx, len * 4)); CK(cuMemAlloc(&dv, k * 4)); CK(cuMemAlloc(&di, k * 4));
  CK(cuMemcpyHtoD(dx, x.data(), len * 4));
  struct { unsigned long long x, v, i; unsigned rows, pad; } p = { dx, dv, di, 1, 0 };
  void* params[] = { &p };
  CUevent a, b; CK(cuEventCreate(&a, 0)); CK(cuEventCreate(&b, 0));
  std::vector<float> t;
  for (int it = 0; it < 300; it++) {
    CK(cuEventRecord(a, 0));
    CK(cuLaunchKernel(fn, 1, 1, 1, threads, 1, 1, 0, 0, params, NULL));
    CK(cuEventRecord(b, 0)); CK(cuEventSynchronize(b));
    float ms; cuEventElapsedTime(&ms, a, b); if (it >= 20) t.push_back(ms * 1000);
  }
  std::sort(t.begin(), t.end());
  std::vector<int> idx(k); std::vector<float> val(k);
  CK(cuMemcpyDtoH(idx.data(), di, k * 4)); CK(cuMemcpyDtoH(val.data(), dv, k * 4));
  int bad = 0; for (int r = 0; r < k; r++) bad += idx[r] != ref[r] || val[r] != x[ref[r]];
  printf("len %d k %d: min %.2f us med %.2f us  mismatches %d\n", len, k, t[0], t[t.size() / 2], bad);
}
