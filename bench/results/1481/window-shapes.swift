// Build and run on a Metal 4 Mac: swiftc -O <file>.swift -o probe && ./probe
// #1481 probe: matmul2d f16 throughput by shape when subsets of S SIMD-groups run their own M x N x 32 product (256 threads).
import Metal
let dev = MTLCreateSystemDefaultDevice()!
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let K = 32, ITER = 256, GROUPS = 4096
func src(_ m: Int, _ n: Int, _ s: Int) -> String { return """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> TT;
kernel void k(device const float* a [[buffer(0)]], device float* c [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sa[64 * 40]; threadgroup half sb[128 * 40];
  for (int i = tid; i < 64 * 40; i += 256) sa[i] = half(a[i]);
  for (int i = tid; i < 128 * 40; i += 256) sb[i] = half(a[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sub = sg / \(s);
  mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(\(m), \(n), \(K), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<\(s)>> mm;
  auto ta = TT(&sa[(sub * \(m)) % 64 * 40], dextents<int32_t, 2>(\(K), \(m)), array<int, 2>({1, 40}));
  auto tb = TT(&sb[(sub * 8) * 40], dextents<int32_t, 2>(\(K), \(n)), array<int, 2>({1, 40}));
  auto cc = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
  for (int i = 0; i < cc.get_capacity(); i++) cc[i] = 0;
  for (int it = 0; it < \(ITER); it++) mm.run(ta, tb, cc);
  float t = 0; for (int i = 0; i < cc.get_capacity(); i++) t += cc[i]; if (t == 12345.678f) c[0] = t;
}
"""}
let a = (0..<(128*40)).map { _ in Float.random(in: -1...1) }
let ba = dev.makeBuffer(bytes: a, length: a.count*4)!, bc = dev.makeBuffer(length: 4096)!
let q = dev.makeCommandQueue()!
for (m, n, s) in [(64, 32, 8), (64, 96, 8), (32, 32, 4), (32, 64, 4), (16, 32, 2), (16, 48, 2), (8, 32, 1), (8, 40, 1), (16, 64, 2), (32, 96, 4)] {
  do {
    let lib = try dev.makeLibrary(source: src(m, n, s), options: opts)
    let p = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
    var best = 1e9
    for _ in 0..<5 {
      let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
      e.setComputePipelineState(p); e.setBuffer(ba, offset: 0, index: 0); e.setBuffer(bc, offset: 0, index: 2)
      e.dispatchThreadgroups(MTLSize(width: GROUPS, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
      best = min(best, cb.gpuEndTime - cb.gpuStartTime)
    }
    let useful = 2.0 * Double(m * n * K * ITER * GROUPS * (8 / s))
    print(String(format: "M=%d N=%d S=%d: %.3f ms, %.2f TFLOPS", m, n, s, best*1e3, useful/best/1e12))
  } catch { print("M=\(m) N=\(n) S=\(s): \(error)".prefix(300)) }
}
