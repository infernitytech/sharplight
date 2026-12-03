// #934: cross-threadgroup hand-off on Metal (last-arriving threadgroup of a row sums 16 groups' partials), four forms: plain / coherent(device)
// accesses x threadgroup_barrier(mem_device) / atomic_thread_fence(thread_scope_device). swiftc -O xwg_stress.swift -o xwg_stress && ./xwg_stress
import Metal
func src(_ coh: Bool, _ fence: Bool) -> String {
  let C = coh ? "coherent(device) " : ""
  let F = fence ? "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);" : "threadgroup_barrier(mem_flags::mem_device);"
  return """
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* part0 [[buffer(0)]], device atomic_uint* arr [[buffer(1)]], device float* o [[buffer(2)]], constant uint& iter [[buffer(3)]],
  uint2 g [[threadgroup_position_in_grid]], uint2 l2 [[thread_position_in_threadgroup]]) { uint l = l2.x;
  \(C)device float* part = (\(C)device float*)part0;
  threadgroup uint last;
  uint row = g.y, split = g.x, ns = 16;
  for (uint i = 0; i < 4; i++) part[((row*ns+split)*256) + l*4+i] = float(iter + split + l*4+i + row);
  \(F)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (l == 0) { last = atomic_fetch_add_explicit(arr + row, 1u, memory_order_relaxed) + 1 == ns; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (last) { \(F)
    for (uint i = 0; i < 4; i++) { float s = 0; for (uint z = 0; z < ns; z++) s += part[((row*ns+z)*256) + l*4+i]; o[row*256+l*4+i] = s; }
    if (l == 0) atomic_store_explicit(arr + row, 0u, memory_order_relaxed);
  }
}
"""
}
let d = MTLCreateSystemDefaultDevice()!
let q = d.makeCommandQueue()!
let rows = 512, ns = 16
for (coh, fence) in [(false,false),(true,false),(false,true),(true,true)] {
  let lib = try! d.makeLibrary(source: src(coh, fence), options: nil)
  let p = try! d.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
  let part = d.makeBuffer(length: rows*ns*256*4, options: .storageModeShared)!
  let arr = d.makeBuffer(length: rows*4, options: .storageModeShared)!; memset(arr.contents(), 0, rows*4)
  let o = d.makeBuffer(length: rows*256*4, options: .storageModeShared)!
  var bad = 0
  for it in 0..<300 {
    var iter = UInt32(it*7)
    let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(p); e.setBuffer(part, offset: 0, index: 0); e.setBuffer(arr, offset: 0, index: 1); e.setBuffer(o, offset: 0, index: 2)
    e.setBytes(&iter, length: 4, index: 3)
    e.dispatchThreadgroups(MTLSize(width: ns, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let op = o.contents().bindMemory(to: Float.self, capacity: rows*256)
    for r in 0..<rows { for j in 0..<256 { var s: Float = 0; for z in 0..<ns { s += Float(Int(iter) + z + j + r) }; if op[r*256+j] != s { bad += 1 } } }
  }
  print("coherent=\(coh) fence=\(fence) bad=\(bad)")
}
