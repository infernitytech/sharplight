#include <cstdio>
#include <cstdint>
#include <cuda.h>
struct __align__(64) TM { uint64_t o[16]; };
__device__ __forceinline__ unsigned sm(const void* p){ return (unsigned)__cvta_generic_to_shared(p); }
__global__ void __launch_bounds__(32) k(const __grid_constant__ TM map, int W, int R, int iters, int nst, int rowsTotal, int* out){
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bar[8];
  int stage = W*R; 
  if(threadIdx.x==0){ for(int s=0;s<nst;s++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(sm(&bar[s]))); asm volatile("fence.mbarrier_init.release.cluster;"); }
  __syncwarp();
  if(threadIdx.x!=0) return;
  int cols = 2048 / W; // step through columns of a 2048-byte wide tensor
  auto issue=[&](int it){ int s=it%nst; unsigned b=sm(&bar[s]);
    asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }"::"r"(b),"r"(stage):"memory");
    int c0 = (it % cols) * W, c1 = ((blockIdx.x * 37 + it / cols) * R) % (rowsTotal - R);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(sm(smem+s*stage)),"l"((uint64_t)&map),"r"(c0),"r"(c1),"r"(b):"memory"); };
  for(int i=0;i<nst;i++) issue(i);
  for(int it=0;it<iters;it++){ int s=it%nst; unsigned ph=(it/nst)&1; unsigned ok=0; while(!ok) asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(sm(&bar[s])),"r"(ph):"memory"); if(it+nst<iters) issue(it+nst); }
  if(smem[5]==123 && smem[77]==45) *out=1;
}
int main(){ int rows=6144; size_t bytes=(size_t)2048*rows; uint8_t* d; cudaMalloc(&d,bytes); cudaMemset(d,1,bytes); int* o; cudaMalloc(&o,4);
  int Ws[]={160,160,160,160}; 
  for(int W: Ws){ int R=128; if(W>=256) R=64; TM m; cuuint64_t dims[2]={2048,(cuuint64_t)rows}; cuuint64_t str[1]={2048}; cuuint32_t box[2]={(cuuint32_t)(W>=256?256:W),(cuuint32_t)R}; cuuint32_t es[2]={1,1};
    int w = W>=256?256:W;
    CUresult r=cuTensorMapEncodeTiled((CUtensorMap*)&m, CU_TENSOR_MAP_DATA_TYPE_UINT8,2,d,dims,str,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(r){printf("enc %d W %d\n",(int)r,W); continue;}
    static int ns=0; int nst = ++ns; int smemB = w*R*nst; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smemB);
    int iters=2000; k<<<170,32,smemB>>>(m,w,R,10,nst,rows,o); cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); k<<<170,32,smemB>>>(m,w,R,iters,nst,rows,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b);
    double tot=(double)w*R*iters*170; printf("box %3d B x %d rows: %.2f TB/s, %.1f rows/clk/SM @2.6GHz  %s\n", w, R, tot/ms/1e9, (double)R*iters/(ms*1e-3)/2.6e9, cudaGetErrorString(cudaGetLastError())); }
}
