// #1341 harness: gemm_fp8_tma.cu (the kernel source, specialized by -D macros) on synthetic operands at one shape.
// Prints the CPU check of 64 rows (sampled), the output hash (bit identity across variants), the cold best µs (L2 flushed) and the
// sustained µs per launch over SUSN back-to-back launches with NVML energy per launch. usage: ./bin T [iters]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <thread>
#include <chrono>
#include <nvml.h>
static const unsigned long long KV_ = K, NV_ = N;
#ifndef KERNEL_SRC
#define KERNEL_SRC "../../../../src/Sharplight.Shaders/Kernels/gemm_fp8_tma.cu"
#endif
#include KERNEL_SRC
#pragma push_macro("K")
#pragma push_macro("N")
#undef K
#undef N
#include <cuda.h>
#pragma pop_macro("K")
#pragma pop_macro("N")
#ifndef F8N_EPI2
#endif
// E4M3 code of v (round to nearest even, saturating at 448).
static int e4m3c(float v){ // e4m3_code of e4m3.slang (round to nearest even, saturating at 448)
  int sign=v<0?0x80:0; float a=fminf(fabsf(v),448.f); if(a<0.015625f) return sign|(int)rintf(a*512.f);
  unsigned b; memcpy(&b,&a,4); b+=0x7FFFFu+((b>>20)&1u); int c=(int)((b>>20)-(120u<<3)); return sign|(c>0x7E?0x7E:c); }
static float e4m3f(int c){ int s=c&0x80, e=(c>>3)&15, m=c&7; float v = e==0? m/512.f : ldexpf(1+m/8.f,e-7); return s?-v:v; }
static void enc(F8nTensorMap* m, const void* base, unsigned long long inner, unsigned long long rows, unsigned long long stride, unsigned boxIn, unsigned boxRows, unsigned long long groups=0, unsigned long long gstride=0){
  int rank=groups?3:2; cuuint64_t dims[3]={inner,rows,groups}; cuuint64_t str[2]={stride,gstride}; cuuint32_t box[3]={boxIn,boxRows,1}; cuuint32_t es[3]={1,1,1};
  CUresult r=cuTensorMapEncodeTiled((CUtensorMap*)m, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, (void*)base, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if(r){ printf("encode failed %d\n",(int)r); exit(1);} }
__global__ void rdflush(const int4* p, size_t n, int* o){ int4 a{0,0,0,0}; for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){int4 v=p[i]; a.x^=v.x;a.y^=v.y;} if(a.x==12345&&a.y==777) *o=1; }
static F8nParams P; static int g_grid;
static void launch(){ gemm_fp8_tma<<<g_grid, F8N_THREADS, F8N_SHARED>>>(P); }
int main(int argc,char**argv){
  int T=atoi(argv[1]); int iters=argc>2?atoi(argv[2]):0;
  if(T>XCAP){ printf("T > XCAP\n"); return 1; }
  const size_t RS=F8N_RS, GB=F8N_GROUP_BYTES; const int nk=K/128; const int NW = DUAL?2:1;
  std::mt19937 rng(5); std::uniform_int_distribution<int> ui(0,0x7D);
  // x: XCAP rows of K codes + K/32 bytes (the row's f32 block scales), then the dense scale copy [nk][XCAP]
  std::vector<unsigned char> x((size_t)XCAP*RS + (size_t)nk*XCAP*4, 0);
  std::vector<float> xs((size_t)XCAP*nk, 1.f);
  // Gaussian values quantized as quantize_fp8 with E4M3_UE8M0 does (per 128-value block, scale 2^ceil(log2(amax / 448))); UNIFORM=1: random codes
  const bool uni=getenv("UNIFORM")!=nullptr; std::normal_distribution<float> nd(0.f,1.f);
  for(int t=0;t<T;t++){ for(int b=0;b<nk;b++){ float s;
      if(uni){ for(int k=b*128;k<b*128+128;k++) x[(size_t)t*RS+k]=ui(rng)|((rng()&1)<<7); s=ldexpf(1.f,-6-(int)(rng()%3)); }
      else { float v[128], am=0; for(int i=0;i<128;i++){ v[i]=nd(rng); am=fmaxf(am,fabsf(v[i])); } s=ldexpf(1.f,(int)ceilf(log2f(am/448.f)));
        for(int i=0;i<128;i++) x[(size_t)t*RS+b*128+i]=e4m3c(v[i]/s); } xs[(size_t)t*nk+b]=s; memcpy(&x[(size_t)t*RS+K+b*4],&s,4); memcpy(&x[(size_t)XCAP*RS+((size_t)b*XCAP+t)*4],&s,4);} }
  // W: N/128 groups of [128 rows][K codes] + [nk][128] f32 scales; per-channel (one non-power-of-two scale per row, #1339's kept rows)
  std::vector<std::vector<unsigned char>> w(NW, std::vector<unsigned char>((size_t)N/128*GB));
  std::vector<std::vector<float>> wsr(NW, std::vector<float>(N));
  std::vector<float> wv(K);
  for(int m=0;m<NW;m++) for(int n=0;n<N;n++){ unsigned char* grp=&w[m][(size_t)(n/128)*GB]; int r=n%128; float s;
    if(uni){ for(int k=0;k<K;k++) grp[(size_t)r*K+k]=ui(rng)|((rng()&1)<<7); s=ldexpf(1.f+(rng()%1000)/1000.f,-12); }
    else { float am=0; for(int k=0;k<K;k++){ wv[k]=nd(rng)*0.02f; am=fmaxf(am,fabsf(wv[k])); } s=am/448.f; for(int k=0;k<K;k++) grp[(size_t)r*K+k]=e4m3c(wv[k]/s); } if(getenv("POW2W")) s=ldexpf(1.f,-12); wsr[m][n]=s; for(int b=0;b<nk;b++) memcpy(grp+(size_t)128*K+(size_t)b*512+r*4,&s,4); }
  unsigned char *dx,*dw; float* dy;
  cudaMalloc(&dx,x.size()); cudaMemcpy(dx,x.data(),x.size(),cudaMemcpyHostToDevice);
  size_t WB=(size_t)N/128*GB; cudaMalloc(&dw,WB*NW); for(int m=0;m<NW;m++) cudaMemcpy(dw+m*WB,w[m].data(),WB,cudaMemcpyHostToDevice);
#if MULTI
  const int ON = N; // the concatenated outputs: member widths MULTI_O1, ... (dense rows each)
  size_t ys=(size_t)T*ON;
#elif QOUT
  size_t ys=((size_t)XCAP*F8N_QRS + (size_t)(N/128)*XCAP*4 + 3)/4;
#else
  size_t ys=(size_t)T*Y_STRIDE;
#endif
  cudaMalloc(&dy,ys*4); cudaMemset(dy,0,ys*4);
  memset(&P,0,sizeof P); P.x=dx; P.w=dw; P.T=T;
  enc(&P.mx, dx, K, XCAP, RS, 128, 128);
#if DUAL
  P.w2=dw+WB; P.y=dy;
  enc(&P.mw, dw, K, 128, K, 128, 64, N/128, GB); enc(&P.mw2, dw+WB, K, 128, K, 128, 64, N/128, GB);
#elif MULTI
  // members: rows [0, O1), [O1, O2), [O2, N) of the one weight buffer (each member's own groups), outputs dense per member
  P.y=dy; P.w_1=dw+(size_t)MULTI_O1/128*GB; P.y_1=dy+(size_t)T*MULTI_O1;
  enc(&P.mw, dw, K, 128, K, 128, 128, MULTI_O1/128, GB);
#if MULTI > 2
  P.w_2=dw+(size_t)MULTI_O2/128*GB; P.y_2=P.y_1+(size_t)T*(MULTI_O2-MULTI_O1);
  enc(&P.mw_1, P.w_1, K, 128, K, 128, 128, (MULTI_O2-MULTI_O1)/128, GB); enc(&P.mw_2, P.w_2, K, 128, K, 128, 128, (N-MULTI_O2)/128, GB);
#else
  enc(&P.mw_1, P.w_1, K, 128, K, 128, 128, (N-MULTI_O1)/128, GB);
#endif
#else
  P.y=dy; enc(&P.mw, dw, K, 128, K, 128, 128, N/128, GB);
#if F8N_RES
  P.res=dy; // #1899: the residual add in place, as the engine's o / down projections (F8N_RES) run it
#endif
#endif
#if F8N_SK
  { int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); cudaMalloc(&P.part,(size_t)sms*128*128*4); cudaMalloc(&P.flags,sms*4); cudaMemset(P.flags,0,sms*4); }
#endif
  { cudaError_t e=cudaFuncSetAttribute(gemm_fp8_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, F8N_SHARED); if(e){ printf("smem attr %s\n",cudaGetErrorString(e)); return 1; } }
  int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); if(getenv("SMS")) sms=atoi(getenv("SMS"));
  unsigned tiles=(T+F8N_BM-1)/F8N_BM*(N/F8N_WALK); g_grid = tiles<(unsigned)sms?tiles:sms;
  launch(); cudaError_t e=cudaDeviceSynchronize(); if(e){printf("err %s\n",cudaGetErrorString(e));return 1;}
  std::vector<float> y(ys); cudaMemcpy(y.data(),dy,ys*4,cudaMemcpyDeviceToHost);
  { unsigned long long h=1469598103934665603ull; const unsigned char* yb=(const unsigned char*)y.data(); for(size_t i=0;i<ys*4;i++){ h^=yb[i]; h*=1099511628211ull; } printf("yhash %016llx\n",h); }
#if !DUAL && !QOUT
  if(!getenv("NOCHECK")){ double err=0,nrm=0; int bad=0;
    for(int c=0;c<64;c++){ int t=(int)((long long)c*(T-1)/63); for(int n=0;n<N;n+=7){ double r=0; const unsigned char* gw=&w[0][(size_t)(n/128)*GB+(size_t)(n%128)*K];
      for(int k=0;k<K;k++) r+= (double)e4m3f(x[(size_t)t*RS+k])*xs[(size_t)t*nk+k/128]*e4m3f(gw[k]); r*=wsr[0][n];
      float got;
#if MULTI
      { int first=0,width=MULTI_O1; float* base=y.data(); if(n>=MULTI_O1){ first=MULTI_O1; base=y.data()+(size_t)T*MULTI_O1;
#if MULTI > 2
        width=MULTI_O2-MULTI_O1; if(n>=MULTI_O2){ first=MULTI_O2; width=N-MULTI_O2; base=y.data()+(size_t)T*MULTI_O2; }
#else
        width=N-MULTI_O1;
#endif
        } size_t idx=(size_t)t*width+(n-first);
#if F8N_Y16
        { unsigned short hb=((unsigned short*)base)[idx]; unsigned u=(unsigned)hb<<16; memcpy(&got,&u,4); }
#else
        got=base[idx];
#endif
      }
#elif F8N_Y16
      { unsigned short hb=((unsigned short*)y.data())[(size_t)t*Y_STRIDE+n]; unsigned u=(unsigned)hb<<16; memcpy(&got,&u,4); }
#else
      got=y[(size_t)t*Y_STRIDE+n];
#endif
      double d=got-r; err+=d*d; nrm+=r*r; if(fabs(d)>1e-2*(fabs(r)+1e-3)) bad++; } }
    printf("check rel L2 err %.3e, bad %d\n", sqrt(err/nrm), bad); }
#endif
  if(iters){ cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b); for(int i=0;i<5;i++) launch();
    void* fl; cudaMalloc(&fl,256<<20); cudaMemset(fl,0,256<<20); float best=1e9;
    for(int r=0;r<iters;r++){ rdflush<<<376,512>>>((const int4*)fl,(256<<20)/16,(int*)fl); cudaEventRecord(a); launch(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best)best=ms;}
    nvmlInit(); nvmlDevice_t nd; nvmlDeviceGetHandleByIndex(0,&nd);
    int susn=getenv("SUSN")?atoi(getenv("SUSN")):2000; unsigned long long e0,e1;
    for(int r=0;r<200;r++) launch(); // settle at the cap
    cudaDeviceSynchronize(); nvmlDeviceGetTotalEnergyConsumption(nd,&e0);
    cudaEventRecord(a); for(int r=0;r<susn;r++) launch(); cudaEventRecord(b);
    while(cudaEventQuery(b)==cudaErrorNotReady) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    cudaEventSynchronize(b); nvmlDeviceGetTotalEnergyConsumption(nd,&e1); float sus; cudaEventElapsedTime(&sus,a,b);
    double joules=(e1-e0)/1000.0; printf("energy %.1f mJ/launch avg %.0f W ", joules*1e3/susn, joules/(sus/1e3));
    sus/=susn; printf("sustained %.1f us T=%d best %.1f us %.0f TFLOPS sustained\n", sus*1e3, T, best*1e3, 2.0*T*N*NW*(double)K/(sus*1e-3)/1e12); }
}
