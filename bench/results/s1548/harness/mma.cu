// Peak mma.sync m16n8k16 f16 rate with f32 vs f16 accumulation (#1548): nvcc -O3 -arch=sm_120 mma.cu -o mma && ./mma
#include <cstdio>
#include <cuda_runtime.h>
template<int ACC16>
__global__ void k(float* out, int iters){
  unsigned a[4]={threadIdx.x,threadIdx.x*3,threadIdx.x*5,threadIdx.x*7}, b0=threadIdx.x*11,b1=threadIdx.x*13;
  float c[8][4]={}; unsigned h[8][2]={};
  for(int i=0;i<iters;i++){
#pragma unroll
    for(int j=0;j<8;j++){
      if(ACC16) asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};":"+r"(h[j][0]),"+r"(h[j][1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
      else asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[j][0]),"+f"(c[j][1]),"+f"(c[j][2]),"+f"(c[j][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
    }
  }
  float s=0; for(int j=0;j<8;j++) s+=c[j][0]+c[j][3]+h[j][0]+h[j][1];
  if(s==1.2345f) out[0]=s;
}
int main(){float*o;cudaMalloc(&o,4);int sms;cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
 for(int acc=0;acc<2;acc++) for(int w=4;w<=16;w*=2){ int iters=20000; cudaEvent_t e0,e1;cudaEventCreate(&e0);cudaEventCreate(&e1);
  for(int r=0;r<2;r++){cudaEventRecord(e0); if(acc) k<1><<<sms,w*32>>>(o,iters); else k<0><<<sms,w*32>>>(o,iters); cudaEventRecord(e1);cudaEventSynchronize(e1);}
  float ms;cudaEventElapsedTime(&ms,e0,e1); double fl=2.0*16*8*16*8.0*iters*w*sms; printf("acc16=%d warps %d: %.1f TFLOPS\n",acc,w,fl/ms/1e9);}
}
