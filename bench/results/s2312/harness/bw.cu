#include <cstdio>
__global__ void cp(const float4* a, float4* b, size_t n){ size_t i = blockIdx.x*(size_t)blockDim.x+threadIdx.x; for(; i<n; i+= (size_t)gridDim.x*blockDim.x) b[i]=a[i]; }
int main(){ size_t bytes = 54ull<<20; float4 *a,*b; cudaMalloc(&a,bytes); cudaMalloc(&b,bytes); size_t n=bytes/16; cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
for(int r=0;r<3;r++){ cudaEventRecord(e0); for(int i=0;i<200;i++) cp<<<188*8,256>>>(a,b,n); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms,e0,e1); printf("copy 54MB->54MB: %.1f us, %.0f GB/s\n", ms*5, 2*bytes/(ms*5e-6)/1e9);} }
