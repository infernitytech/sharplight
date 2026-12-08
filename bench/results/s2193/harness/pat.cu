#include <cstdio>
#include <cuda_runtime.h>
static __device__ __forceinline__ uint4 ldw(const unsigned char* p){ uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v; }
// mode 0: gemm pattern: warp owns RF*16 rows (row stride K) and a K range (KS splits); per step lane(g,c) loads rows g,g+8 of each frag at [kb*128 + c*16] and +64
// mode 1: contiguous: warp reads the same number of bytes from one contiguous region, 512B per instruction
template<int MODE, int RF, int DEPTH>
__global__ void k(const unsigned char* w, int K, int N, int KS, unsigned* out){
  int lane=threadIdx.x&31, warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5; int g=lane>>2,c=lane&3;
  int tiles = N/(16*RF); int tile = warp / KS, ks = warp % KS; if(tile>=tiles) return;
  int nkb = K/128/KS; unsigned acc=0;
  if(MODE==0){
    const unsigned char* base = w + (size_t)tile*16*RF*K + (size_t)g*K + c*16 + (size_t)ks*nkb*128;
    for(int kb=0; kb<nkb; kb+=DEPTH){
      uint4 v[DEPTH][RF][4];
#pragma unroll
      for(int d=0; d<DEPTH; d++)
#pragma unroll
      for(int f=0;f<RF;f++){ const unsigned char* p = base + (size_t)f*16*K + (size_t)(kb+d)*128; v[d][f][0]=ldw(p); v[d][f][1]=ldw(p+64); v[d][f][2]=ldw(p+8*K); v[d][f][3]=ldw(p+8*K+64);} 
#pragma unroll
      for(int d=0; d<DEPTH; d++)
#pragma unroll
      for(int f=0;f<RF;f++) acc ^= v[d][f][0].x ^ v[d][f][1].y ^ v[d][f][2].z ^ v[d][f][3].w;
    }
  } else {
    size_t region = (size_t)16*RF*K/KS; const unsigned char* base = w + (size_t)warp*region + lane*16;
    for(int kb=0; kb<nkb; kb+=DEPTH){
      uint4 v[DEPTH][RF][4];
#pragma unroll
      for(int d=0; d<DEPTH; d++)
#pragma unroll
      for(int f=0;f<RF;f++) {
#pragma unroll
       for(int q=0;q<4;q++) v[d][f][q]=ldw(base + ((size_t)((kb+d)*RF*4 + f*4+q))*512);
      }
#pragma unroll
      for(int d=0; d<DEPTH; d++)
#pragma unroll
      for(int f=0;f<RF;f++) acc ^= v[d][f][0].x ^ v[d][f][1].y ^ v[d][f][2].z ^ v[d][f][3].w;
    }
  }
  if(acc==0x1234567) out[0]=acc;
}
template<int MODE,int RF,int DEPTH> void run(const unsigned char* w, int K, int N, int KS, int thr, unsigned* o, size_t copyBytes, int copies){
  int warps = N/(16*RF)*KS; int blocks=(warps*32+thr-1)/thr; cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  float best=1e9; for(int r=0;r<5;r++){ cudaEventRecord(a); for(int c=0;c<copies;c++) k<MODE,RF,DEPTH><<<blocks,thr>>>(w+(size_t)c*copyBytes,K,N,KS,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(r>0&&ms<best)best=ms; }
  double bytes=(double)N*K; printf("mode %d RF %d D %d KS %d thr %d: %.1f us/launch %.3f TB/s\n",MODE,RF,DEPTH,KS,thr,best*1e3/copies, bytes*copies/best/1e9);
}
int main(){
  int K=5120,N=34816; size_t cb=(size_t)N*K; int copies=8; unsigned char* w; unsigned* o; cudaMalloc(&w, cb*copies); cudaMalloc(&o,4); cudaMemset(w,1,cb*copies);
  for(int ks: {4,8}) for(int thr: {128,256}) {
    run<0,4,1>(w,K,N,ks,thr,o,cb,copies); run<1,4,1>(w,K,N,ks,thr,o,cb,copies);
    run<0,2,2>(w,K,N,ks,thr,o,cb,copies); run<1,2,2>(w,K,N,ks,thr,o,cb,copies);
    run<0,4,2>(w,K,N,ks,thr,o,cb,copies); run<1,4,2>(w,K,N,ks,thr,o,cb,copies);
  }
}
