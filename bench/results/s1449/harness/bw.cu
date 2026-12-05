#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const uint4* p, size_t n, unsigned* o){ uint4 a={0,0,0,0}; for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){uint4 v=__ldcs(p+i); a.x^=v.x;a.y^=v.y;a.z^=v.z;a.w^=v.w;} if((a.x^a.y^a.z^a.w)==0x12345678) *o=1;}
int main(){ size_t B=(size_t)512<<20; void* p; cudaMalloc(&p,B); cudaMemset(p,1,B); unsigned* o; cudaMalloc(&o,4);
 cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
 for(int g: {128*4, 128*8, 128*16, 128*32}){ float best=1e9; for(int it=0;it<10;it++){cudaEventRecord(a); rd<<<g,256>>>((uint4*)p,B/16,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best)best=ms;} printf("grid %d: %.1f GB/s\n",g,B/best/1e6);} }
