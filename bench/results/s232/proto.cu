// CUDA prototype of topk_rows_sg (#435, benchmarks §232) with per-phase clock64 stamps (threads 0 and WG-1). Rows from extract_rows.py in the
// working directory. nvcc -O3 -arch=sm_120 proto.cu -o proto -DLEN=8400 -DROWK=9 (24000: -DROWK=24). Not the shipped kernel: topk.slang is.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#ifndef WG
#define WG 1024
#endif
#define K 300
#define P2 512
#define SG 32
#define WAVES (WG / SG)
#define PARTS (WG / K)
#ifndef CAND
#define CAND WG
#endif
__device__ __forceinline__ unsigned key_of(float v) {
  if (isnan(v)) return 0xFFFFFFFFu;
  unsigned u = __float_as_uint(v == 0.0f ? 0.0f : v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned wprefix(unsigned v) {  // exclusive
  unsigned lane = threadIdx.x & 31, x = v;
  for (int o = 1; o < 32; o <<= 1) { unsigned y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
  return x - v;
}
__shared__ unsigned sHist[2048];
__shared__ unsigned sW1[WAVES], sW2[WAVES];
__shared__ unsigned sPrefix, sRem, sBinCount;
__shared__ uint2 sCand[CAND];
__shared__ uint4 sPairs[P2 / 2];
__shared__ unsigned sRank[P2];

__shared__ uint2 sList[WG];
__shared__ unsigned sCnt[2];
__device__ __forceinline__ bool better(unsigned ka, unsigned ia, unsigned kb, unsigned ib) { return ka > kb || (ka == kb && ia < ib); }
// Rank of the item (k, i) of this thread among the items of threads [0, n) (threads >= n pass padding (0, ~0)); items move between lanes.
__shared__ unsigned sRk[WG];
// Ranks of the items of threads [0, n) (threads >= n pass padding (0, ~0)): warp bitonic sorts into best-first lists of 32 in sList,
// then every (item, other list) pair is a binary search, spread over the workgroup, its count added to sRk[item]. On return thread t
// owns item t of sList (its sorted position) and gets its rank. Two barriers.
__device__ __forceinline__ unsigned rank_sorted(unsigned tid, unsigned n, unsigned& k, unsigned& i) {
  unsigned lane = tid & 31;
  if (tid / 32 < (n + 31) / 32)
  for (unsigned size = 2; size <= 32; size <<= 1)
    for (unsigned stride = size >> 1; stride; stride >>= 1) {
      unsigned ko = __shfl_xor_sync(0xffffffff, k, stride), io = __shfl_xor_sync(0xffffffff, i, stride);
      bool lower = (lane & stride) == 0;
      bool desc = (lane & size) == 0 || size == 32;
      bool otherBetter = better(ko, io, k, i);
      bool take = (lower == desc) ? otherBetter : !otherBetter;
      if (take) { k = ko; i = io; }
    }
  unsigned lists = (n + 31) / 32, padded = lists * 32;
  if (tid < padded) { sList[tid] = make_uint2(k, i); sRk[tid] = lane; }
  __syncthreads();
  // warp w takes blocks b = w, w + WAVES, ...: item list b / lists against list b % lists, lane = item
  for (unsigned b = tid / 32; b < lists * lists; b += WAVES) {
    unsigned wi = b / lists, o = b - wi * lists;
    if (o == wi) continue;
    uint2 me = sList[wi * 32 + lane];
    const uint2* L = sList + o * 32; unsigned c = 0;
#pragma unroll
    for (unsigned st = 16; st; st >>= 1) { uint2 e = L[c + st - 1]; if (better(e.x, e.y, me.x, me.y)) c += st; }
    if (c == 31) { uint2 e = L[31]; if (better(e.x, e.y, me.x, me.y)) c = 32; }
    if (c) atomicAdd(&sRk[wi * 32 + lane], c);
  }
  __syncthreads();
  return tid < padded ? sRk[tid] : 0xFFFFFFFFu;
}
__device__ __forceinline__ void put(unsigned slot, unsigned k, unsigned i) {
  if (slot & 1) { sPairs[slot >> 1].z = k; sPairs[slot >> 1].w = i; } else { sPairs[slot >> 1].x = k; sPairs[slot >> 1].y = i; }
}
__device__ __forceinline__ void scan_pair(unsigned tid, unsigned gt, unsigned eq, unsigned& gb, unsigned& eb) {
  unsigned g = wprefix(gt), e = wprefix(eq);
  if ((tid & 31) == 31) { sW1[tid / 32] = g + gt; sW2[tid / 32] = e + eq; }
  __syncthreads();
#ifdef SHFL_TOTALS
  unsigned lane = tid & 31, w = tid / 32;
  unsigned a = lane < w ? sW1[lane] : 0, b = lane < w ? sW2[lane] : 0;
  for (int o = 16; o; o >>= 1) { a += __shfl_xor_sync(0xffffffff, a, o); b += __shfl_xor_sync(0xffffffff, b, o); }
  g += a; e += b;
#else
  for (unsigned w = 0; w < tid / 32; w++) { g += sW1[w]; e += sW2[w]; }
#endif
  gb = g; eb = e;
}
__device__ __forceinline__ void select_bins(unsigned tid, unsigned base, unsigned bins, unsigned shift, unsigned prefix, unsigned remaining) {
  unsigned c = tid < bins ? sHist[base + bins - 1 - tid] : 0;
  unsigned inc = wprefix(c) + c;
  if (tid < 256 && (tid & 31) == 31) sW1[tid / 32] = inc;
  __syncthreads();
  if (tid < bins) {
    for (unsigned w = 0; w < tid / 32; w++) inc += sW1[w];
    unsigned above = inc - c;
    if (above < remaining && inc >= remaining) { sPrefix = prefix | ((bins - 1 - tid) << shift); sRem = remaining - above; }
  }
  __syncthreads();
}
#define LOW_PASSES(LOOP, KEY) \
  for (unsigned pass = 0; pass < 3; pass++) { \
    unsigned width = pass < 2 ? 8 : 5, shift = pass == 0 ? 13 : (pass == 1 ? 5 : 0); \
    unsigned mask = ~((1u << (shift + width)) - 1u), base = (pass & 1) * 256, prefix = sPrefix, remaining = sRem; \
    LOOP { unsigned key = KEY; if ((key & mask) == prefix) atomicAdd(&sHist[base + ((key >> shift) & ((1u << width) - 1))], 1u); } \
    if (tid < 256 && pass > 0) sHist[(base ^ 256) + tid] = 0; \
    __syncthreads(); \
    select_bins(tid, base, 1u << width, shift, prefix, remaining); }
#define STAMP(n) if (tid == 0 || tid == WG - 1) { clk[(tid ? 16 : 0) + n] = clock64(); }
__global__ void __launch_bounds__(WG) topk(const float* __restrict__ xr, float* vals, int* idx, long long* clk) {
  unsigned tid = threadIdx.x, kSel = K, len = LEN;
  STAMP(0)
  unsigned begin = tid, count = len > tid ? (len - tid + WG - 1) / WG : 0;
  unsigned keys[ROWK];
#pragma unroll
  for (unsigned s = 0; s < ROWK; s++) keys[s] = s < count ? key_of(xr[s * WG + tid]) : 0u;
#define FOR(s) _Pragma("unroll") for (unsigned s = 0; s < ROWK; s++) if (s < count)
  for (unsigned b = tid; b < 2048; b += WG) sHist[b] = 0;
  __syncthreads();
  STAMP(1)
  FOR(s) atomicAdd(&sHist[keys[s] >> 21], 1u);
  __syncthreads();
  STAMP(2)
  {
    const unsigned BPT = 2048 / WG; unsigned top = 2047 - tid * BPT, counts[BPT], sum = 0;
#pragma unroll
    for (unsigned i = 0; i < BPT; i++) { counts[i] = sHist[top - i]; sum += counts[i]; }
    unsigned above = wprefix(sum);
    if ((tid & 31) == 31) sW1[tid / 32] = above + sum;
    __syncthreads();
    for (unsigned w = 0; w < tid / 32; w++) above += sW1[w];
#pragma unroll
    for (unsigned i = 0; i < BPT; i++) {
      if (above < kSel && above + counts[i] >= kSel) { sPrefix = (top - i) << 21; sRem = kSel - above; sBinCount = counts[i]; }
      above += counts[i];
    }
  }
  __syncthreads();
  STAMP(3)
  unsigned bin = sPrefix >> 21, n = kSel - sRem + sBinCount;
  if (tid == 0) sCnt[0] = 0;
  __syncthreads();
  STAMP(4)
  // all elements at or above the k-th key's bin, unordered (n <= WG here)
  FOR(s) { unsigned k = keys[s]; if ((k >> 21) >= bin) { unsigned q = atomicAdd(&sCnt[0], 1u); sCand[q] = make_uint2(k, s * WG + tid); } }
  __syncthreads();
  STAMP(5)
  unsigned mk = 0, mi = 0xFFFFFFFFu;
  if (tid < n) { uint2 c = sCand[tid]; mk = c.x; mi = c.y; }
  STAMP(6)
  unsigned rank = rank_sorted(tid, n, mk, mi);
  STAMP(7)
  if (rank < kSel) { vals[rank] = xr[mi]; idx[rank] = mi; }
  STAMP(8)
}
int main(int argc, char** argv) {
  int len = LEN; std::vector<float> x(len); std::vector<int> ref(K);
  char nm[64]; sprintf(nm, "row%d.bin", len); FILE* f = fopen(nm, "rb"); if (fread(x.data(), 4, len, f) != (size_t)len) return 1; fclose(f);
  sprintf(nm, "ref%d.bin", len); f = fopen(nm, "rb"); if (fread(ref.data(), 4, K, f) != K) return 1; fclose(f);
  float *dx, *dv; int* di; long long* dc; cudaMalloc(&dx, len * 4); cudaMalloc(&dv, K * 4); cudaMalloc(&di, K * 4); cudaMalloc(&dc, 32 * 8);
  cudaMemcpy(dx, x.data(), len * 4, cudaMemcpyHostToDevice);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); std::vector<float> t;
  long long best[32]; for (int i = 0; i < 32; i++) best[i] = 1LL << 60;
  for (int it = 0; it < 300; it++) {
    cudaEventRecord(a); topk<<<1, WG>>>(dx, dv, di, dc); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); if (it >= 20) t.push_back(ms * 1000);
    long long c[32]; cudaMemcpy(c, dc, 32 * 8, cudaMemcpyDeviceToHost);
    if (it >= 20) for (int i = 1; i <= 8; i++) { best[i] = std::min(best[i], c[i] - c[i - 1]); best[16 + i] = std::min(best[16 + i], c[16 + i] - c[16 + i - 1]); }
  }
  std::sort(t.begin(), t.end());
  std::vector<int> idx(K); std::vector<float> val(K); cudaMemcpy(idx.data(), di, K * 4, cudaMemcpyDeviceToHost); cudaMemcpy(val.data(), dv, K * 4, cudaMemcpyDeviceToHost);
  int bad = 0; for (int r = 0; r < K; r++) bad += idx[r] != ref[r] || val[r] != x[ref[r]];
  printf("len %d: min %.2f us med %.2f us bad %d | cycles t0:", len, t[0], t[t.size() / 2], bad);
  for (int i = 1; i <= 8; i++) printf(" %lld", best[i]); printf(" | tLast:"); for (int i = 1; i <= 8; i++) printf(" %lld", best[16 + i]); printf("\n");
  cudaError_t e = cudaGetLastError(); if (e) printf("err %s\n", cudaGetErrorString(e));
}
