// #1387 harness: gemm_mmq_native.cu (MQN_FMT 61, Q4Z_G32, raw ring) specialized by -D macros on synthetic operands at one shape.
// x: q8_1 rows [K int8][K/32 float2 (d, d * sum q)]; w: Q4Z_G32 rows of K/32 blocks { f16 d; f16 z; u8 qs[16] }.
// Prints a CPU check of sampled outputs (single form), the output hash, the cold best µs (L2 flushed) and the sustained µs and NVML
// energy per launch over SUSN back-to-back launches after 200 warm-up launches. usage: ./bin T [iters]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <thread>
#include <chrono>
#include <cuda_fp16.h>
#include <nvml.h>
#if MQN_DUAL
#define MQN_EPI2(a, b) ((a) / (1.0f + __expf(-(a))) * (b))
#endif
#ifndef KERNEL_SRC
#define KERNEL_SRC "../../../../src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu"
#endif
#include KERNEL_SRC
static const unsigned long long KK = K, NN = N;
#undef K
#undef N
__global__ void rdflush(const int4* p, size_t n, int* o){ int4 a{0,0,0,0}; for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){int4 v=p[i]; a.x^=v.x;a.y^=v.y;} if(a.x==12345&&a.y==777) *o=1; }
static MqnParams P; static dim3 g_grid;
static void launch(){ gemm_mmq_native<<<g_grid, MQN_THREADS, MQN_SMEM_BYTES>>>(P); }
int main(int argc,char**argv){
  int T=atoi(argv[1]); int iters=argc>2?atoi(argv[2]):0;
  const int NW = MQN_DUAL?2:1; const size_t QR = KK + KK/4, RB = KK/32*20;
  std::mt19937 rng(7); std::normal_distribution<float> nd(0.f,1.f);
  std::vector<unsigned char> x((size_t)T*QR); std::vector<float> xf((size_t)T*KK);
  for(int t=0;t<T;t++) for(size_t b=0;b<KK/32;b++){ float v[32], am=0; for(int i=0;i<32;i++){ v[i]=nd(rng); am=fmaxf(am,fabsf(v[i])); }
    float d=am/127.f; int s=0; for(int i=0;i<32;i++){ int q=(int)roundf(v[i]/d); s+=q; x[t*QR+b*32+i]=(unsigned char)(signed char)q; xf[t*KK+b*32+i]=q*d; }
    float2 ds={d,d*s}; memcpy(&x[t*QR+KK+b*8],&ds,8); }
  std::vector<std::vector<unsigned char>> w(NW, std::vector<unsigned char>(NN*RB));
  for(int m=0;m<NW;m++) for(size_t n=0;n<NN;n++) for(size_t b=0;b<KK/32;b++){ unsigned char* blk=&w[m][n*RB+b*20];
    __half d=__float2half(0.002f*(1+(rng()%1000)/1000.f)), z=__float2half((float)(rng()%16)); memcpy(blk,&d,2); memcpy(blk+2,&z,2);
    for(int i=0;i<16;i++) blk[4+i]=(unsigned char)rng(); }
  unsigned char *dx,*dw; float* dy;
  cudaMalloc(&dx,x.size()); cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice);
  cudaMalloc(&dw,NN*RB*NW); for(int m=0;m<NW;m++) cudaMemcpy(dw+m*NN*RB,w[m].data(),NN*RB,cudaMemcpyHostToDevice);
  size_t ys=(size_t)T*NN; cudaMalloc(&dy,ys*4); cudaMemset(dy,0,ys*4);
  memset(&P,0,sizeof P); P.x=dx; P.w=dw; P.y=dy; P.T=T;
#if MQN_DUAL
  P.w_1=dw+NN*RB;
#endif
#if MQN_Y8 || MQN_Y8_ARG
  cudaMalloc(&P.y8,(size_t)T*(NN+NN/4));
#endif
  { cudaError_t e=cudaFuncSetAttribute(gemm_mmq_native, cudaFuncAttributeMaxDynamicSharedMemorySize, MQN_SMEM_BYTES); if(e){ printf("smem attr %s (%d)\n",cudaGetErrorString(e),(int)MQN_SMEM_BYTES); return 1; } }
#ifndef GRID_Y
#define GRID_Y ((NN*NW+MQN_BN-1)/MQN_BN)
#endif
  g_grid=dim3((T+MQN_BM-1)/MQN_BM, GRID_Y, 1);
  launch(); cudaError_t e=cudaDeviceSynchronize(); if(e){printf("err %s\n",cudaGetErrorString(e));return 1;}
  std::vector<float> y(ys); cudaMemcpy(y.data(),dy,ys*4,cudaMemcpyDeviceToHost);
  { unsigned long long h=1469598103934665603ull; const unsigned char* yb=(const unsigned char*)y.data(); for(size_t i=0;i<ys*4;i++){ h^=yb[i]; h*=1099511628211ull; } printf("yhash %016llx ",h); }
  if(!getenv("NOCHECK")){ double err=0,nrm=0;
    for(int c=0;c<32;c++){ int t=(int)((long long)c*(T-1)/31); for(size_t n=c%7;n<NN;n+=37){ double r[2]={0,0};
      for(int m=0;m<NW;m++) for(size_t b=0;b<KK/32;b++){ const unsigned char* blk=&w[m][n*RB+b*20]; __half hd,hz; memcpy(&hd,blk,2); memcpy(&hz,blk+2,2); float d=__half2float(hd), z=__half2float(hz);
        for(int i=0;i<32;i++){ int q = i<16 ? (blk[4+i]&15) : (blk[4+i-16]>>4); r[m]+= (double)xf[t*KK+b*32+i]*(q-z)*d; } }
      double ref = MQN_DUAL ? r[0]/(1+exp(-r[0]))*r[1] : r[0]; double dd=y[(size_t)t*NN+n]-ref; err+=dd*dd; nrm+=ref*ref; } }
    printf("check rel L2 err %.3e\n", sqrt(err/nrm)); } else printf("\n");
  if(iters){ cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b); for(int i=0;i<5;i++) launch();
    void* fl; cudaMalloc(&fl,256<<20); cudaMemset(fl,0,256<<20); float best=1e9;
    for(int r=0;r<iters;r++){ rdflush<<<376,512>>>((const int4*)fl,(256<<20)/16,(int*)fl); cudaEventRecord(a); launch(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best)best=ms;}
    nvmlInit(); nvmlDevice_t nvd; nvmlDeviceGetHandleByIndex(0,&nvd);
    int susn=getenv("SUSN")?atoi(getenv("SUSN")):1500; unsigned long long e0,e1;
    for(int r=0;r<300;r++) launch();
    cudaDeviceSynchronize(); nvmlDeviceGetTotalEnergyConsumption(nvd,&e0);
    cudaEventRecord(a); for(int r=0;r<susn;r++) launch(); cudaEventRecord(b);
    while(cudaEventQuery(b)==cudaErrorNotReady) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    cudaEventSynchronize(b); nvmlDeviceGetTotalEnergyConsumption(nvd,&e1); float sus; cudaEventElapsedTime(&sus,a,b);
    unsigned clk; nvmlDeviceGetClockInfo(nvd,NVML_CLOCK_SM,&clk);
    double joules=(e1-e0)/1000.0; printf("energy %.1f mJ/launch avg %.0f W clk %u ", joules*1e3/susn, joules/(sus/1e3), clk);
    sus/=susn; printf("sustained %.1f us T=%d best %.1f us %.0f TOPS sustained\n", sus*1e3, T, best*1e3, 2.0*T*NN*NW*(double)KK/(sus*1e-3)/1e12); }
}
