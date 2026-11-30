#include <cstdio>
__global__ void rd(const uint4* p, size_t n, unsigned* out){ unsigned s=0; for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){uint4 v=__ldg(p+i); s^=v.x^v.y^v.z^v.w;} if(s==12345)out[0]=s;}
int main(){ for(size_t mb: {5,16,28,256,1024}){ size_t bytes=mb<<20; uint4*p; unsigned*o; cudaMalloc(&p,bytes); cudaMalloc(&o,4); cudaMemset(p,1,bytes);
 cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b); float best=1e9; for(int it=0;it<50;it++){ cudaEventRecord(a); rd<<<82*16,256>>>(p,bytes/16,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best)best=ms;}
 printf("%zu MB: %.1f us %.0f GB/s\n",mb,best*1000,bytes/best/1e6); cudaFree(p);} }
