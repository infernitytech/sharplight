// Read bandwidth of the M6: a kernel summing a large buffer (float4 loads), best of 20 runs.
import Metal
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const float4* a [[buffer(0)]], device float* o [[buffer(1)]], constant uint& n [[buffer(2)]],
               uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {
  float4 s = 0; for (uint i = gid; i < n; i += gs) s += a[i];
  if (s.x + s.y + s.z + s.w == 12345.f) o[0] = 1;
}
"""
let lib = try! dev.makeLibrary(source: src, options: nil)
let p = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "rd")!)
let q = dev.makeCommandQueue()!
for mb in [16, 64, 256, 512] {
  let bytes = mb << 20
  let a = dev.makeBuffer(length: bytes, options: .storageModePrivate)!
  let o = dev.makeBuffer(length: 16, options: .storageModeShared)!
  var n = UInt32(bytes / 16)
  var best = 1e9
  for _ in 0..<20 {
    let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(p); e.setBuffer(a, offset: 0, index: 0); e.setBuffer(o, offset: 0, index: 1); e.setBytes(&n, length: 4, index: 2)
    e.dispatchThreads(MTLSize(width: 12 * 1024 * 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    best = min(best, cb.gpuEndTime - cb.gpuStartTime)
  }
  print(String(format: "%4d MiB: %.1f GB/s (%.1f us)", mb, Double(bytes) / best / 1e9, best * 1e6))
}
