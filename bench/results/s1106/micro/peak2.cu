#include <cstdio>
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sa, unsigned sb){
  asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb)); }
__global__ void __launch_bounds__(256) k(float* out, int iters, unsigned seed){
  unsigned a[FM][4], b[FN][2], sa[FM], sb[FN];
  for(int i=0;i<FM;i++){ for(int e=0;e<4;e++) a[i][e]=seed*(threadIdx.x+i*4+e)*2654435761u; sa[i]=0x38383838u+i; }
  for(int j=0;j<FN;j++){ b[j][0]=seed^(threadIdx.x+j)*7919; b[j][1]=b[j][0]*31; sb[j]=0x38383838u+j; }
  float c[FM][FN][4]={};
  for(int it=0;it<iters;it++){
#pragma unroll
    for(int i=0;i<FM;i++)
#pragma unroll
      for(int j=0;j<FN;j++) mma(c[i][j],a[i],b[j][0],b[j][1],sa[i],sb[j]);
  }
  float s=0; for(int i=0;i<FM;i++) for(int j=0;j<FN;j++) s+=c[i][j][0]+c[i][j][3]; if(s==1.2345f) out[0]=s;
}
int main(){ float* o; cudaMalloc(&o,4); int iters=2000;
 for(int bps=1;bps<=2;bps++){ int blocks=170*bps, w=8; k<<<blocks,w*32>>>(o,10,1); cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b); cudaEventRecord(a); k<<<blocks,w*32>>>(o,iters,3); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b);
 double fl=2.0*16*8*64*FM*FN*(double)iters*w*blocks; printf("FM %d FN %d, 8 warps x %d blocks/SM: %.0f TFLOPS %s\n",FM,FN,bps,fl/ms/1e9, cudaGetErrorString(cudaGetLastError())); }
}
