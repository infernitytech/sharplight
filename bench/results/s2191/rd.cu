// #2191: read ceiling of the RTX PRO 6000 Max-Q (300 W cap): ld.global.nc 16-byte loads over 16 copies of a 55.7 MB buffer, back to back,
// for several grids (~1.55 TB/s at every grid). nvcc -ccbin g++-15 -O3 -arch=sm_120 rd.cu -o rd && ./rd
#include <cstdio>
#include <cuda_runtime.h>
#define LAYERS 16
__global__ void rd(const uint4* __restrict__ p, size_t n16, unsigned* out, int unroll_dummy){
  size_t per = (n16 + gridDim.x - 1)/gridDim.x; size_t b = blockIdx.x*per, e = min(n16, b+per);
  unsigned acc=0;
  for(size_t i=b+threadIdx.x;i<e;i+=blockDim.x*4){
    uint4 v[4];
#pragma unroll
    for(int u=0;u<4;u++){ size_t j=i+u*blockDim.x; if(j<e) asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v[u].x),"=r"(v[u].y),"=r"(v[u].z),"=r"(v[u].w):"l"(p+j)); else v[u]=make_uint4(0,0,0,0);}
#pragma unroll
    for(int u=0;u<4;u++) acc^=v[u].x^v[u].y^v[u].z^v[u].w;
  }
  if(acc==0x12345678) out[0]=acc;
}
int main(){
  size_t bytes = 111411200/2; // ~ one gate matrix 55.7MB
  uint4* w[LAYERS]; for(int l=0;l<LAYERS;l++){cudaMalloc(&w[l],bytes); cudaMemset(w[l],l,bytes);} unsigned* o; cudaMalloc(&o,4);
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  for(int blocks: {188, 376, 752, 1504}) for(int th: {256,512,1024}){
    float best=1e9; for(int pass=0;pass<3;pass++){ cudaEventRecord(a); for(int i=0;i<10*LAYERS;i++) rd<<<blocks,th>>>(w[i%LAYERS],bytes/16,o,0); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); best=fminf(best,ms/(10*LAYERS));}
    printf("blocks %d threads %d: %.1f us %.0f GB/s\n",blocks,th,best*1e3,bytes/best/1e6);
  }
}
