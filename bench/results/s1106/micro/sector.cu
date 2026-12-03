#include <cstdio>
#include <cstdint>
__device__ __forceinline__ unsigned sm(const void* p){ return (unsigned)__cvta_generic_to_shared(p); }
// copy CH 16-byte chunks per 32-byte sector (1: only first half; 2: whole sector), stage 40KB of useful bytes, 3 stages
template<int CH> __global__ void __launch_bounds__(256) k(const uint8_t* src, size_t bufBytes, int iters, int* out){
  extern __shared__ __align__(128) uint8_t smem[];
  const int STAGE=40960, NST=2; unsigned tid=threadIdx.x; int acc=0;
  size_t base=((size_t)blockIdx.x*7919*STAGE*2)%(bufBytes/2);
  auto issue=[&](int it){ int s=it%NST; const uint8_t* g=src+(base+(size_t)it*STAGE*(CH==1?2:1))%(bufBytes-2*STAGE);
    for(int i=tid;i<STAGE/16;i+=256){ size_t off = CH==1 ? (size_t)i*32 : (size_t)i*16; asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sm(smem+s*STAGE+i*16)),"l"(g+off)); }
    asm volatile("cp.async.commit_group;"); };
  issue(0);
  for(int it=0;it<iters;it++){ asm volatile("cp.async.wait_group 0;"); __syncthreads(); acc+=smem[(it%NST)*STAGE+tid]; __syncthreads(); if(it+1<iters) issue(it+1); else asm volatile("cp.async.commit_group;"); }
  if(acc==1234567) *out=acc; }
template<int CH> void run(const uint8_t* s,size_t b,int* o){ cudaFuncSetAttribute(k<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, 81920);
  k<CH><<<170,256,81920>>>(s,b,10,o); cudaEvent_t a,e; cudaEventCreate(&a); cudaEventCreate(&e); cudaEventRecord(a); k<CH><<<170,256,81920>>>(s,b,400,o); cudaEventRecord(e); cudaEventSynchronize(e); float ms; cudaEventElapsedTime(&ms,a,e);
  printf("CH %d: useful %.2f TB/s\n",CH,40960.0*400*170/ms/1e9); }
int main(){ size_t b=24<<20; uint8_t* s; cudaMalloc(&s,b); int* o; cudaMalloc(&o,4); run<2>(s,b,o); run<1>(s,b,o); run<2>(s,b,o); run<1>(s,b,o); }
