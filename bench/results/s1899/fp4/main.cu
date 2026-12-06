#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <thread>
#include <chrono>
#include <nvml.h>
float* g_ys;
#ifndef F4_QOUT
#define F4_QOUT 0
#endif
void launch_q(const float*, unsigned char*, unsigned);
#if EXP_TIME
void dump_x();
#endif
void launch_g(const unsigned char*, const unsigned char*, float*, unsigned, cudaStream_t, size_t);
static float e2m1(int c){ static const float m[8]={0,0.5f,1,1.5f,2,3,4,6}; return (c&8)?-m[c&7]:m[c&7]; }
static float e4m3(int c){ int e=(c>>3)&15, m=c&7; return e==0? m/512.f : ldexpf(1+m/8.f,e-7); }
__global__ void cmpk(const unsigned* a, const unsigned* b, size_t n, unsigned* bad){ for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) if(a[i]!=b[i]) atomicAdd(bad,1u); }
__global__ void rdflush(const int4* p, size_t n, int* o){ int4 a{0,0,0,0}; for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){int4 v=p[i]; a.x^=v.x;a.y^=v.y;} if(a.x==12345&&a.y==777) *o=1; }
int main(int argc,char**argv){
  int T=atoi(argv[1]); int iters=argc>2?atoi(argv[2]):0;
  const int Kv=K, Nv=N; const int WBB = F4_GS?40:36; size_t WRB=(size_t)Kv/64*WBB; size_t XGB=(size_t)128*(Kv/2+Kv/16+4); size_t XRB=XGB/128; int TP=(T+127)/128*128;
  std::mt19937 rng(5); std::normal_distribution<float> nd(0,1); std::uniform_int_distribution<int> ui(0,255);
  std::vector<float> x((size_t)T*Kv); for(auto&v:x) v=nd(rng)*(1+ (rng()%7==0?5:0));
  int NW = DUAL?2:1; std::vector<std::vector<unsigned char>> w(NW, std::vector<unsigned char>(WRB*Nv));
  for(int m=0;m<NW;m++) for(int n=0;n<Nv;n++){ float g = 0.01f*(1+n%3); for(int b=0;b<Kv/64;b++){ unsigned char* blk=&w[m][n*WRB+b*WBB]; int o=0; if(F4_GS){memcpy(blk,&g,4);o=4;} for(int s=0;s<4;s++) blk[o+s]=0x30+ui(rng)%24; for(int i=0;i<32;i++) blk[o+4+i]=ui(rng);} }
  float *dx,*dy; unsigned char *dq,*dw,*dw2;
  cudaMalloc(&dx,x.size()*4); cudaMalloc(&dq,XRB*TP); cudaMalloc(&dw,WRB*Nv*NW); size_t ys=(size_t)T*Y_STRIDE;
#if F4_QOUT
  ys=((size_t)TP/128*128*(Nv/2+Nv/16+4)+3)/4; cudaMalloc(&g_ys,(size_t)T*(Nv/16)*4); cudaMemset(g_ys,0,(size_t)T*(Nv/16)*4);
#endif
  cudaMalloc(&dy,ys*4); cudaMemset(dy,0,ys*4);
  cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice);
#ifndef F4_WP
#define F4_WP 0
#endif
  size_t WMB = WRB*Nv; // bytes per weight matrix on the device
  size_t WGB=F4_GS?(size_t)128*(Kv/2+Kv/16+4):(size_t)128*WRB; // planar group stride (#1269: NVFP4_GS at the planar size)
  if(F4_WP && Nv%128){ printf("F4_WP needs N %% 128 == 0\n"); return 1; }
  for(int m=0;m<NW;m++){
    if(!F4_WP){ cudaMemcpy(dw+m*WRB*Nv,w[m].data(),WRB*Nv,cudaMemcpyHostToDevice); continue; }
    std::vector<unsigned char> r(WMB,0);
    for(int n=0;n<Nv;n++){ unsigned char* grp=&r[(size_t)(n/128)*WGB]; int gr=n%128; float g=1;
      for(int b=0;b<Kv/64;b++){ unsigned char* blk=&w[m][n*WRB+b*WBB]; int o=0; if(F4_GS){memcpy(&g,blk,4);o=4;}
        memcpy(grp+(size_t)gr*(Kv/2)+b*32, blk+o+4, 32);
        for(int s=0;s<4;s++){ int gi=b*4+s; grp[(size_t)128*(Kv/2)+(size_t)(gi/8)*1024+gr*8+gi%8]=blk[o+s]; } }
      if(F4_GS) memcpy(grp+(size_t)128*(Kv/2+Kv/16)+gr*4,&g,4); }
    cudaMemcpy(dw+m*WMB,r.data(),WMB,cudaMemcpyHostToDevice); }
  launch_q(dx,dq,T);
  std::vector<unsigned char> q(XRB*TP); cudaMemcpy(q.data(),dq,q.size(),cudaMemcpyDeviceToHost);
  // dequantized activations and quantization error
  std::vector<double> xd((size_t)T*Kv); double qe=0,qn=0;
  for(int t=0;t<T;t++){ unsigned char* grp=&q[(t/128)*XGB]; int gr=t%128; unsigned char* codes=grp+(size_t)gr*(Kv/2); unsigned char* sc=grp+(size_t)128*(Kv/2)+gr*8; float gx; memcpy(&gx,grp+(size_t)128*(Kv/2+Kv/16)+gr*4,4);
    for(int k=0;k<Kv;k++){ int gi=k/16, j=k%16; int byte=codes[gi*8+(j%8)]; int code = j<8? byte&15 : byte>>4; xd[(size_t)t*Kv+k]=e2m1(code)*e4m3(sc[(gi/8)*1024+gi%8])*gx; double d=xd[(size_t)t*Kv+k]-x[(size_t)t*Kv+k]; qe+=d*d; qn+=x[(size_t)t*Kv+k]*(double)x[(size_t)t*Kv+k]; } }
  printf("activation quant rel L2 err %.4f\n", sqrt(qe/qn));
  // reference GEMM using dequantized x
  std::vector<std::vector<double>> wd(NW, std::vector<double>((size_t)Nv*Kv));
  for(int m=0;m<NW;m++) for(int n=0;n<Nv;n++){ for(int b=0;b<Kv/64;b++){ unsigned char* blk=&w[m][n*WRB+b*WBB]; float g=1; int o=0; if(F4_GS){memcpy(&g,blk,4);o=4;} for(int s=0;s<4;s++) for(int j=0;j<16;j++){ int byte=blk[o+4+s*8+(j%8)]; int code=j<8?byte&15:byte>>4; wd[m][(size_t)n*Kv+b*64+s*16+j]=e2m1(code)*e4m3(blk[o+s])*g; } } }
  launch_g(dq,dw,dy,T,0,WMB); cudaError_t e=cudaDeviceSynchronize(); if(e){printf("err %s\n",cudaGetErrorString(e));return 1;}
#if EXP_TIME
  for(int r=0;r<20;r++) launch_g(dq,dw,dy,T,0,WMB); cudaDeviceSynchronize(); dump_x(); for(int r=0;r<20;r++) launch_g(dq,dw,dy,T,0,WMB); cudaDeviceSynchronize(); dump_x();
#endif
  std::vector<float> y(ys); cudaMemcpy(y.data(),dy,ys*4,cudaMemcpyDeviceToHost);
  double err=0,nrm=0,terr=0,tnrm=0; int checkT = (getenv("NOCHECK")||F4_QOUT)?0:(T<64?T:64);
  int stepT = getenv("STRIDET")?atoi(getenv("STRIDET")):1; int bad=0;
  for(int ti=0;ti<checkT;ti++) for(int n=0;n<(DUAL?Nv:Nv);n++){ int t=ti*stepT; if(t>=T) continue; double r0=0,r1=0; for(int k=0;k<Kv;k++){ r0+=xd[(size_t)t*Kv+k]*wd[0][(size_t)n*Kv+k]; if(DUAL) r1+=xd[(size_t)t*Kv+k]*wd[1][(size_t)n*Kv+k]; }
    double ref = DUAL ? (r0/(1+exp(-r0)))*r1 : r0; double d=y[(size_t)t*Y_STRIDE+n]-ref; err+=d*d; nrm+=ref*ref; if(fabs(d)>1e-4*(fabs(ref)+1)){ bad++; static int seen[64][256]; if(!seen[t/128][n/128]++) printf("bad tile t0=%d n0=%d (t=%d)\n",t/128*128,n/128*128,t);}
    if(!DUAL){ double tr=0; for(int k=0;k<Kv;k++) tr+=x[(size_t)t*Kv+k]*wd[0][(size_t)n*Kv+k]; double dt=y[(size_t)t*Y_STRIDE+n]-tr; terr+=dt*dt; tnrm+=tr*tr; } }
  { unsigned long long h=1469598103934665603ull; const unsigned char* yb=(const unsigned char*)y.data(); for(size_t i=0;i<ys*4;i++){ h^=yb[i]; h*=1099511628211ull; } 
#if F4_QOUT
    { std::vector<unsigned char> s2((size_t)T*(Nv/16)*4); cudaMemcpy(s2.data(),g_ys,s2.size(),cudaMemcpyDeviceToHost); for(auto c:s2){ h^=c; h*=1099511628211ull; } }
#endif
    printf("yhash %016llx\n",h); }
  printf("gemm rel L2 err vs dequant ref %.3e, vs exact x %.3e\n", sqrt(err/nrm), sqrt(terr/tnrm));
  if(getenv("STRESS")){ int ns=atoi(getenv("STRESS")); float* ref; unsigned* bad; cudaMalloc(&ref,ys*4); cudaMalloc(&bad,4); cudaMemcpy(ref,dy,ys*4,cudaMemcpyDeviceToDevice); cudaMemset(bad,0,4); int badl=0;
    for(int r=0;r<ns;r++){ cudaMemset(dy,0xff,ys*4); launch_g(dq,dw,dy,T,0,WMB); unsigned before; cmpk<<<340,512>>>((const unsigned*)dy,(const unsigned*)ref,ys,bad); if(r%50==49){ cudaMemcpy(&before,bad,4,cudaMemcpyDeviceToHost); } }
    unsigned b; cudaMemcpy(&b,bad,4,cudaMemcpyDeviceToHost); printf("stress %d launches: %u mismatching words\n",ns,b); }
  if(iters){ cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b); for(int i=0;i<5;i++) launch_g(dq,dw,dy,T,0,WMB);
    void* fl; cudaMalloc(&fl,256<<20); cudaMemset(fl,0,256<<20); float best=1e9; for(int r=0;r<iters;r++){ rdflush<<<328,512>>>((const int4*)fl,(256<<20)/16,(int*)fl); cudaEventRecord(a); launch_g(dq,dw,dy,T,0,WMB); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); if(ms<best)best=ms;}
    double bytes = (double)WRB*Nv*NW + (double)XRB*T; nvmlInit(); nvmlDevice_t nd; { const char* v=getenv("CUDA_VISIBLE_DEVICES"); nvmlDeviceGetHandleByIndex(v?atoi(v):0,&nd); }
    int susn=getenv("SUSN")?atoi(getenv("SUSN")):400; unsigned long long e0,e1; nvmlDeviceGetTotalEnergyConsumption(nd,&e0);
    cudaEventRecord(a); for(int r=0;r<susn;r++) launch_g(dq,dw,dy,T,0,WMB); cudaEventRecord(b);
    double csum=0; int cn=0; double psum=0; while(cudaEventQuery(b)==cudaErrorNotReady){ std::this_thread::sleep_for(std::chrono::milliseconds(20)); unsigned c; unsigned pw; if(cn>=0 && nvmlDeviceGetClockInfo(nd,NVML_CLOCK_SM,&c)==NVML_SUCCESS){ csum+=c; nvmlDeviceGetPowerUsage(nd,&pw); psum+=pw; cn++; } }
    cudaEventSynchronize(b); nvmlDeviceGetTotalEnergyConsumption(nd,&e1); float sus; cudaEventElapsedTime(&sus,a,b);
    double joules=(e1-e0)/1000.0; printf("energy %.1f mJ/launch avg %.0f W clk %.0f MHz (smi %.0f W) ", joules*1e3/susn, joules/(sus/1e3), cn?csum/cn:0, cn?psum/cn/1000:0);
    sus/=susn; printf("sustained %.1f us ", sus*1e3); printf("T=%d best %.1f us  %.0f GB/s  %.1f TFLOPS\n",T,best*1e3,bytes/best/1e6, 2.0*T*Nv*NW*(double)Kv/best/1e9); }
}
