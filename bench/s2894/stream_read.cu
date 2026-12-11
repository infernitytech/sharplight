// #2894: the streaming read rate of the GPU over 84 MB buffers (8 copies, so that L2 holds none of them): 16-byte __ldcg loads by grids of
// 1-8 blocks per SM. RTX PRO 6000 Blackwell Max-Q: 1.59 TB/s at every grid. nvcc -O3 -arch=sm_120 stream_read.cu -o stream_read
#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const uint4* p, size_t n, unsigned* out){unsigned a=0;for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){uint4 v=__ldcg(p+i);a^=v.x^v.w;} if(a==0x1234567)out[0]=a;}
int main(){size_t bytes=84ull<<20; int copies=8; uint4* b; cudaMalloc(&b,bytes*copies); cudaMemset(b,1,bytes*copies); unsigned*o;cudaMalloc(&o,4);
cudaEvent_t e0,e1;cudaEventCreate(&e0);cudaEventCreate(&e1);
for(int gm: {1,2,4,8}) for(int th: {256,512,1024}){ float best=1e9; for(int r=0;r<5;r++){cudaEventRecord(e0); for(int c=0;c<copies;c++) rd<<<188*gm,th>>>((const uint4*)((char*)b+bytes*c),bytes/16,o); cudaEventRecord(e1);cudaEventSynchronize(e1);float ms;cudaEventElapsedTime(&ms,e0,e1); best=fmin(best,ms/copies);} printf("grid %d x %d: %.1f us = %.0f GB/s\n",188*gm,th,best*1e3,bytes/best/1e6);} }
