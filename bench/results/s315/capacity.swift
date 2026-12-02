// #854 (benchmarks §315): elements per thread of matmul2d destination cooperative tensors (8 SIMD-groups) for BQ x N tiles,
// against BQ * roundup(N, 64) / 256 (attention.slang FMT_CAP). Build and run on a Metal 4 Mac: swiftc -O capacity.swift -o capacity && ./capacity

import Metal
let dev = MTLCreateSystemDefaultDevice()!
func src(_ bq: Int, _ n: Int, _ bk: Int, _ nsg: Int) -> String { return """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> TH;
kernel void k(device int* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
  mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(\(bq), \(n), \(bk), false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<\(nsg)>> mm;
  auto c = mm.template get_destination_cooperative_tensor<TH, TH, float>();
  int v = 0; for (int i = 0; i < c.get_capacity(); i++) v += c.is_valid_element(i) ? 1 : 0;
  out[tid * 2] = c.get_capacity(); out[tid * 2 + 1] = v;
}
"""}
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
for (bq, n, bk) in [(32,16,16),(32,32,16),(32,48,16),(32,64,16),(32,80,16),(32,96,16),(32,112,16),(32,128,16),(32,144,16),(32,160,16),(32,176,16),(32,192,16),(32,208,16),(32,224,16),(32,240,16),(32,256,16),(32,272,16),(32,288,16),(32,304,16),(32,320,16),(32,336,16),(32,352,16),(32,368,16),(32,384,16),(32,400,16),(32,416,16),(32,432,16),(32,448,16),(32,464,16),(32,480,16),(32,496,16),(32,512,16),(64,16,16),(64,32,16),(64,48,16),(64,64,16),(64,80,16),(64,96,16),(64,112,16),(64,128,16),(64,144,16),(64,160,16),(64,176,16),(64,192,16),(64,208,16),(64,224,16),(64,240,16),(64,256,16),(64,272,16),(64,288,16),(64,304,16),(64,320,16),(64,336,16),(64,352,16),(64,368,16),(64,384,16),(64,400,16),(64,416,16),(64,432,16),(64,448,16),(64,464,16),(64,480,16),(64,496,16),(64,512,16)] {
  let nsg = 8
  do {
    let lib = try dev.makeLibrary(source: src(bq,n,bk,nsg), options: opts)
    let p = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
    let buf = dev.makeBuffer(length: nsg*32*8, options: .storageModeShared)!
    let q = dev.makeCommandQueue()!; let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(p); e.setBuffer(buf, offset: 0, index: 0)
    e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width: nsg*32, height:1, depth:1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let r = buf.contents().bindMemory(to: Int32.self, capacity: nsg*64)
    var caps = Set<Int32>(); var valid = 0
    for t in 0..<(nsg*32) { caps.insert(r[t*2]); valid += Int(r[t*2+1]) }
    let f = bq * ((n + 63) / 64 * 64) / (nsg * 32); print("BQ=\(bq) N=\(n) capacity \(caps.sorted()) FMT_CAP \(f) \(caps.allSatisfy { Int($0) <= f } ? "covered" : "TOO SMALL") valid \(valid == bq*n)")
  } catch { print("BQ=\(bq) N=\(n): \(error)") }
}
