#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out, int unroll){
  size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; size_t st = (size_t)gridDim.x*blockDim.x;
  unsigned acc=0;
  for(; i + 3*st < n; i += 4*st){ uint4 a=p[i], b=p[i+st], c=p[i+2*st], d=p[i+3*st]; acc ^= a.x^b.y^c.z^d.w; }
  for(; i<n; i+=st){ uint4 a=p[i]; acc^=a.x; }
  if(acc==0x12345678) out[0]=acc;
}
// per-warp contiguous chunk streaming (like a GEMM row stream)
__global__ void rd2(const uint4* __restrict__ p, size_t n, unsigned* out){
  size_t warps = (size_t)gridDim.x*blockDim.x/32; size_t w = (blockIdx.x*(size_t)blockDim.x + threadIdx.x)/32; int lane=threadIdx.x%32;
  size_t per = n / warps; const uint4* q = p + w*per; unsigned acc=0;
  for(size_t i=lane; i+96<per; i+=128){ uint4 a=q[i],b=q[i+32],c=q[i+64],d=q[i+96]; acc^=a.x^b.y^c.z^d.w; }
  if(acc==0x12345678) out[0]=acc;
}
int main(){
  size_t bytes = 178ull<<20; size_t n = bytes/16; uint4* p; unsigned* o; cudaMalloc(&p, bytes*8); cudaMalloc(&o,4); cudaMemset(p,1,bytes*8);
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  for(int bpsm : {1,2,4,8}) for(int thr : {256,512}) {
    float best=1e9;
    for(int r=0;r<20;r++){ const uint4* q = p + (r%8)*n; cudaEventRecord(a); rd<<<sms*bpsm,thr>>>(q,n,o,4); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best)best=ms; }
    float best2=1e9;
    for(int r=0;r<20;r++){ const uint4* q = p + (r%8)*n; cudaEventRecord(a); rd2<<<sms*bpsm,thr>>>(q,n,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best2)best2=ms; }
    printf("bpsm %d thr %d: grid-stride %.1f us %.3f TB/s | chunk %.1f us %.3f TB/s\n", bpsm, thr, best*1e3, bytes/best/1e9, best2*1e3, bytes/best2/1e9);
  }
}
