#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
// usage: bench <file.metal> <kernel> <M tokens> <N rows> <K> <tgM> <tgN> <threads> <shmem>
int main(int argc, char** argv) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0;
    NSError* err = nil;
    NSDate* t0 = [NSDate date];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&err];
    if (!lib) { printf("compile error: %s\n", [[err description] UTF8String]); return 1; }
    printf("compile %.2f s\n", -[t0 timeIntervalSinceNow]);
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:argv[2]]];
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) { printf("pipeline error: %s\n", [[err description] UTF8String]); return 1; }
    int T = atoi(argv[3]), N = atoi(argv[4]), K = atoi(argv[5]), tgM = atoi(argv[6]), tgN = atoi(argv[7]), thr = atoi(argv[8]), shm = atoi(argv[9]);
    printf("maxThreads %lu, threadExecutionWidth %lu\n", ps.maxTotalThreadsPerThreadgroup, ps.threadExecutionWidth);
    id<MTLBuffer> x = [dev newBufferWithLength:(size_t)T*K*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w = [dev newBufferWithLength:(size_t)N*K*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [dev newBufferWithLength:(size_t)T*N*4 options:MTLResourceStorageModeShared];
    float* xp = x.contents; _Float16* wp = w.contents;
    srand(1);
    for (long i = 0; i < (long)T*K; i++) xp[i] = (rand() % 17 - 8) / 8.0f;
    for (long i = 0; i < (long)N*K; i++) wp[i] = (_Float16)((rand() % 9 - 4) / 4.0f);
    int dims[4] = {T, N, K, 0};
    id<MTLCommandQueue> q = [dev newCommandQueue];
    double best = 1e9;
    for (int rep = 0; rep < 12; rep++) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:ps];
      [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:y offset:0 atIndex:2];
      [e setBytes:dims length:16 atIndex:3];
      if (shm) [e setThreadgroupMemoryLength:shm atIndex:0];
      for (int it = 0; it < 10; it++)
        [e dispatchThreadgroups:MTLSizeMake((N + tgN - 1) / tgN, (T + tgM - 1) / tgM, 1) threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000 / 10;
      if (rep > 1 && ms < best) best = ms;
    }
    printf("%.3f ms per GEMM, %.2f TFLOPS\n", best, 2.0 * T * N * K / best / 1e9);
    // check a few outputs
    float* yp = y.contents; double maxerr = 0;
    for (int s = 0; s < 64; s++) {
      int t = (s * 7919) % T, n = (s * 104729) % N; double ref = 0;
      for (int k = 0; k < K; k++) ref += (double)(_Float16)xp[(long)t*K+k] * (double)wp[(long)n*K+k];
      double d = fabs(ref - yp[(long)t*N+n]); if (d > maxerr) maxerr = d;
    }
    printf("max abs err (64 samples): %g\n", maxerr);
  }
  return 0;
}
