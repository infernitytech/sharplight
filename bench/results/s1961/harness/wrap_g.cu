// KERN: the kernel source (default: this checkout's; build.sh / mk.sh pass -DKERN=\"kern.cu\" for a patched copy)
#ifdef KERN
#include KERN
#else
#include "../../../../src/Sharplight.Shaders/Kernels/gemm_fp4_native.cu"
#endif
#include <cstdio>
static const unsigned long long KV_=K, NV_=N;
#pragma push_macro("K")
#pragma push_macro("N")
#pragma push_macro("S")
#undef K
#undef N
#undef S
#include <cuda.h>
#pragma pop_macro("K")
#pragma pop_macro("N")
#pragma pop_macro("S")
#include <cstring>
#if F4_TMA
static void enc(F4nTensorMap* m, const void* base, unsigned long long inner, unsigned long long rows, unsigned long long stride, unsigned boxIn, unsigned boxRows, int swz, unsigned long long groups=0, unsigned long long gstride=0, unsigned boxG=1){
  int rank=groups?3:2; cuuint64_t dims[3]={inner,rows,groups}; cuuint64_t str[2]={stride,gstride}; cuuint32_t box[3]={boxIn,boxRows,boxG}; cuuint32_t es[3]={1,1,1};
  CUresult r=cuTensorMapEncodeTiled((CUtensorMap*)m, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, (void*)base, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
     swz==128?CU_TENSOR_MAP_SWIZZLE_128B:swz==64?CU_TENSOR_MAP_SWIZZLE_64B:CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if(r){ printf("encode failed %d\n",(int)r); exit(1);} }
#endif
void launch_g(const unsigned char* x, const unsigned char* w, float* y, unsigned T, cudaStream_t s, size_t wmb){
  static F4nParams p; p.x=x; p.w=w; p.y=y; p.T=T;
#if F4_QOUT
  { extern float* g_ys; p.ys=g_ys; }
#endif
#if DUAL
  p.w2=w+wmb;
#endif
#if F4_SKARGS
  // #1961: the stream-K partials (one 256 x 128 f32 tile per block) and their flags (zero; every launch leaves them zero).
  { static float* skw=0; static unsigned* skf=0; if(!skw){ int n; cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0); n*=F4_MINB; if(getenv("SMS")) n=atoi(getenv("SMS"));
      cudaMalloc(&skw,(size_t)n*F4_BM*F4_BN*4); cudaMalloc(&skf,(size_t)n*64*4); cudaMemset(skf,0,(size_t)n*64*4);} p.skw=skw; p.skf=skf; }
#endif
#if F4_RES
  p.res=y; // #1899: the residual add in place, as the engine's down projection (F4_RES) runs it
#endif
#if F4_TMA
  enc(&p.mx, x, K/2, 128, K/2, 64, F4_BM > 128 ? 128 : F4_BM, 64, (T+127)/128, F4_XGB, F4_BM > 128 ? F4_BM / 128 : 1);
#if F4_WP
  enc(&p.mw, w, K/2, 128, K/2, 64, F4_BOUT, 64, N/128, F4_WGB, 1);
#if DUAL
  enc(&p.mw2, p.w2, K/2, 128, K/2, 64, F4_BOUT, 64, N/128, F4_WGB, 1);
#endif
#else
  enc(&p.mw, w, F4_WRB, N, F4_WRB, 96, F4_BOUT, 0);
#if DUAL
  enc(&p.mw2, p.w2, F4_WRB, N, F4_WRB, 96, F4_BOUT, 0);
#endif
#endif
#if F4_TSTORE
  { cuuint64_t dims[2]={N,T}; cuuint64_t str[1]={(cuuint64_t)Y_STRIDE*4}; cuuint32_t box[2]={32,8}; cuuint32_t es[2]={1,1};
    CUresult r=cuTensorMapEncodeTiled((CUtensorMap*)&p.my, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, (void*)y, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); if(r){printf("y encode %d\n",(int)r); exit(1);} }
  size_t smem = F4_STAGES*F4_STAGE_BYTES + 1024 + F4_CWARPS*F4_TSB*1024;
#else
  size_t smem = F4_STAGES*F4_STAGE_BYTES + 64;
#endif
#else
  size_t smem = F4_STAGES*F4_STAGE_BYTES;
#endif
  static int sms=0; if(!sms){ cudaError_t e=cudaFuncSetAttribute(gemm_fp4_native, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); if(e) printf("smem attr %s\n",cudaGetErrorString(e)); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);}
  dim3 grid((T+F4_BM-1)/F4_BM, (N+F4_BOUT-1)/F4_BOUT);
#if F4_PERSIST
  unsigned tiles = grid.x*grid.y; static int gsm = getenv("SMS")?atoi(getenv("SMS")):sms*F4_MINB; grid = dim3(tiles < (unsigned)gsm ? tiles : gsm);
#endif
  gemm_fp4_native<<<grid, F4_THREADS, smem, s>>>(p);
}
#if EXP_TIME
void dump_x(){ unsigned long long h[10]; cudaMemcpyFromSymbol(h, g_x, sizeof h); printf("head-wait %.1f%% drain %.1f%% drain+scales %.1f%% ", 100.0*h[7]/h[2], 100.0*h[8]/h[2], 100.0*h[9]/h[2]); printf("consumer warps %llu: wait %.1f%% store %.1f%% of %.0f clk; producer %llu: empty-wait %.1f%% of %.0f clk\n", h[3], 100.0*h[0]/h[2], 100.0*h[1]/h[2], (double)h[2]/h[3], h[6], 100.0*h[4]/h[5], (double)h[5]/h[6]); unsigned long long z[10]={0}; cudaMemcpyToSymbol(g_x, z, sizeof z); }
#endif
