#include <cstdio>
#include <cuda_runtime.h>
static __device__ __forceinline__ uint4 ldw(const unsigned char* p){ uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v; }
// mode 3: warp owns R rows and a K slice (KS splits); per instruction all lanes read 512 B of one row; U instructions in flight (U rows at once or U K-steps)
template<int R, int U>
__global__ void rows(const unsigned char* w, int K, int N, int KS, unsigned* out){
  int lane=threadIdx.x&31, warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
  int tiles=N/R; int tile=warp/KS, ks=warp%KS; if(tile>=tiles) return;
  int span=K/KS; const unsigned char* base=w+(size_t)tile*R*K+(size_t)ks*span+lane*16; unsigned acc=0;
  for(int r=0;r<R;r++){
    const unsigned char* p=base+(size_t)r*K;
    for(int o=0;o<span;o+=512*U){
      uint4 v[U];
#pragma unroll
      for(int u=0;u<U;u++) v[u]= (o+u*512<span)? ldw(p+o+u*512) : make_uint4(0,0,0,0);
#pragma unroll
      for(int u=0;u<U;u++) acc^=v[u].x^v[u].w;
    }
  }
  if(acc==0x1234567) out[0]=acc;
}
// mode 4: warp reads R rows at the same time (one instruction per row, U K-steps): R*U instructions in flight
template<int R, int U>
__global__ void rowsPar(const unsigned char* w, int K, int N, int KS, unsigned* out){
  int lane=threadIdx.x&31, warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
  int tiles=N/R; int tile=warp/KS, ks=warp%KS; if(tile>=tiles) return;
  int span=K/KS; const unsigned char* base=w+(size_t)tile*R*K+(size_t)ks*span+lane*16; unsigned acc=0;
  for(int o=0;o<span;o+=512*U){
    uint4 v[R][U];
#pragma unroll
    for(int r=0;r<R;r++)
#pragma unroll
    for(int u=0;u<U;u++) v[r][u]= (o+u*512<span)? ldw(base+(size_t)r*K+o+u*512) : make_uint4(0,0,0,0);
#pragma unroll
    for(int r=0;r<R;r++)
#pragma unroll
    for(int u=0;u<U;u++) acc^=v[r][u].x^v[r][u].w;
  }
  if(acc==0x1234567) out[0]=acc;
}
template<typename F> void run(const char* name, F kern, int R, const unsigned char* w, int K, int N, int KS, int thr, unsigned* o, size_t cb, int copies){
  int warps=N/R*KS; int blocks=(warps*32+thr-1)/thr; cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  float best=1e9; for(int r=0;r<5;r++){ cudaEventRecord(a); for(int c=0;c<copies;c++) kern<<<blocks,thr>>>(w+(size_t)c*cb,K,N,KS,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(r>0&&ms<best)best=ms; }
  printf("%s R %d KS %d thr %d warps %d: %.1f us %.3f TB/s\n",name,R,KS,thr,warps,best*1e3/copies,(double)N*K*copies/best/1e9);
}
int main(){
  int K=5120,N=34816; size_t cb=(size_t)N*K; int copies=8; unsigned char* w; unsigned* o; cudaMalloc(&w,cb*copies); cudaMalloc(&o,4); cudaMemset(w,1,cb*copies);
  for(int ks: {1,2,5}) for(int thr: {128,256}) {
    run("rows<8,2>",rows<8,2>,8,w,K,N,ks,thr,o,cb,copies);
    run("rows<16,4>",rows<16,4>,16,w,K,N,ks,thr,o,cb,copies);
    run("rowsPar<4,2>",rowsPar<4,2>,4,w,K,N,ks,thr,o,cb,copies);
    run("rowsPar<8,1>",rowsPar<8,1>,8,w,K,N,ks,thr,o,cb,copies);
    run("rowsPar<8,2>",rowsPar<8,2>,8,w,K,N,ks,thr,o,cb,copies);
  }
}
