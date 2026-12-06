// #1957: DRAM read ceiling of the RTX 5090 (470 MiB read with 16-byte loads, L2 flushed): nvcc -O3 -gencode arch=compute_120,code=sm_120 read_ceiling.cu
#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const uint4* p, size_t n, unsigned* out){ unsigned a=0; for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){uint4 v=__ldg(p+i);a^=v.x^v.y^v.z^v.w;} if(a==0x12345)out[0]=a;}
int main(){ size_t bytes=470ull<<20; uint4* p; cudaMalloc(&p,bytes); cudaMemset(p,1,bytes); unsigned* o; cudaMalloc(&o,4); char* fl; cudaMalloc(&fl,256<<20);
cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
for(int bl : {170*2,170*4,170*8,170*16}) for (int th : {128,256,512}) { float best=1e9; for(int r=0;r<10;r++){cudaMemset(fl,r,256<<20); cudaEventRecord(a); rd<<<bl,th>>>(p,bytes/16,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best)best=ms;} printf("%d x %d: %.1f us %.3f TB/s\n",bl,th,best*1e3,bytes/(best*1e-3)/1e12);} }
