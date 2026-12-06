// Build and run on a Metal 4 Mac: swiftc -O <file>.swift -o probe && ./probe
// #1481 probe: matmul2d (64 x N x 32, 8 SIMD-groups, operands in threadgroup memory) by operand type vs simdgroup f32 8x8 products.
import Metal
let dev = MTLCreateSystemDefaultDevice()!
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let K = 32, M = 64, ITER = 256, GROUPS = 4096
func tmSrc(_ t: String, _ n: Int, _ parts: Int) -> String { return """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
typedef tensor<threadgroup \(t), dextents<int32_t, 2>, tensor_inline> TT;
kernel void k(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* c [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
  threadgroup \(t) sa[\(M) * \(K)]; threadgroup \(t) sb[\(n) * \(K)];
  for (int i = tid; i < \(M * K); i += 256) sa[i] = \(t)(a[i]);
  for (int i = tid; i < \(n * K); i += 256) sb[i] = \(t)(b[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(\(M), \(n), \(K), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> mm;
  auto ta = TT(&sa[0], dextents<int32_t, 2>(\(K), \(M)), array<int, 2>({1, \(K)}));
  auto tb = TT(&sb[0], dextents<int32_t, 2>(\(K), \(n)), array<int, 2>({1, \(K)}));
  auto cc = mm.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
  for (int i = 0; i < cc.get_capacity(); i++) cc[i] = 0;
  for (int it = 0; it < \(ITER); it++) { for (int p = 0; p < \(parts); p++) mm.run(ta, tb, cc); }
  if (g == 0) cc.store(tensor(c, dextents<int32_t, 2>(\(n), \(M))));
  else { float s = 0; for (int i = 0; i < cc.get_capacity(); i++) s += cc[i]; if (s == 12345.678f) c[0] = s; }
}
"""}
func sgSrc(_ n: Int) -> String { return """
#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* c [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sa[\(M) * \(K)]; threadgroup float sb[\(n) * 32];
  for (int i = tid; i < \(M * K); i += 256) sa[i] = a[i];
  for (int i = tid; i < \(n * 32); i += 256) sb[i] = b[(i / 32) * \(K) + i % 32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 acc[\(n / 8)]; for (int f = 0; f < \(n / 8); f++) acc[f] = simdgroup_float8x8(0);
  simdgroup_float8x8 qa[\(K / 8)]; for (int s = 0; s < \(K / 8); s++) simdgroup_load(qa[s], &sa[sg * 8 * \(K) + s * 8], \(K));
  for (int it = 0; it < \(ITER); it++) for (int s = 0; s < \(K / 8); s++) for (int f = 0; f < \(n / 8); f++) {
    simdgroup_float8x8 bb; simdgroup_load(bb, &sb[f * 8 * 32 + (s % 4) * 8], 32, 0, true);
    simdgroup_multiply_accumulate(acc[f], qa[s], bb, acc[f]); }
  float s = 0; for (int f = 0; f < \(n / 8); f++) s += acc[f].thread_elements()[0]; if (s == 12345.678f) c[0] = s;
}
"""}
let a = (0..<(M*K)).map { _ in Float.random(in: -1...1) }
let b = (0..<(512*K)).map { _ in Float.random(in: -1...1) }
let ba = dev.makeBuffer(bytes: a, length: a.count*4)!, bb = dev.makeBuffer(bytes: b, length: b.count*4)!, bc = dev.makeBuffer(length: M*512*4)!
let q = dev.makeCommandQueue()!
func run(_ name: String, _ src: String, _ n: Int, _ parts: Int) {
  do {
    let lib = try dev.makeLibrary(source: src, options: opts)
    let p = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
    var best = 1e9
    for _ in 0..<5 {
      let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
      e.setComputePipelineState(p); e.setBuffer(ba, offset: 0, index: 0); e.setBuffer(bb, offset: 0, index: 1); e.setBuffer(bc, offset: 0, index: 2)
      e.dispatchThreadgroups(MTLSize(width: GROUPS, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
      best = min(best, cb.gpuEndTime - cb.gpuStartTime)
    }
    let flops = 2.0 * Double(M * n * K * ITER * GROUPS * parts)
    var err = 0.0, ref = 0.0
    if parts == 1 && !name.hasPrefix("sg") {
      let r = bc.contents().bindMemory(to: Float.self, capacity: M*n)
      for i in 0..<M { for j in 0..<n { var s = 0.0; for kk in 0..<K { s += Double(a[i*K+kk]) * Double(b[j*K+kk]) }; s *= Double(ITER); let d = Double(r[i*n+j]) - s; err += d*d; ref += s*s } }
    }
    print(String(format: "%@ N=%d parts=%d: %.3f ms, %.2f TFLOPS (per part), rel rms err %.2e", name, n, parts, best*1e3, flops/best/1e12, (err/max(ref,1e-30)).squareRoot()))
  } catch { print("\(name) N=\(n): \(error)".prefix(400)) }
}
for n in [32, 96] {
  run("half", tmSrc("half", n, 1), n, 1)
  run("half x3", tmSrc("half", n, 3), n, 3)
  run("float", tmSrc("float", n, 1), n, 1)
  run("bfloat", tmSrc("bfloat", n, 1), n, 1)
  run("sg f32", sgSrc(n), n, 1)
}
