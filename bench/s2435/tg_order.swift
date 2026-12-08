// #2435: in which order does the GPU start the threadgroups of a dispatch? Each threadgroup (128 threads, as gemm_sg's) takes a ticket
// from an atomic counter when it starts, spins for a while (so that groups overlap as a GEMM's do) and stores the ticket at its grid
// position. Prints the ticket map of a W x H grid (x across) and how far the start order is from x-fastest row order.
// build / run: swiftc -O bench/s2435/tg_order.swift -o /tmp/tg_order && /tmp/tg_order 40 16 [spin = 20000]
import Foundation
import Metal

let src = """
#include <metal_stdlib>
using namespace metal;
struct P { uint w; uint spin; };
kernel void k(device atomic_uint* counter [[buffer(0)]], device uint* out [[buffer(1)]], constant P& p [[buffer(2)]],
              uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint ticket;
    if (tid == 0) ticket = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = float(tid);
    for (uint i = 0; i < p.spin; i++) s = s * 1.0001f + 0.5f;
    if (tid == 0) out[gid.y * p.w + gid.x] = ticket + (s < 0 ? 1u : 0u);
}
"""
let args = CommandLine.arguments
let w = args.count > 1 ? Int(args[1])! : 40, h = args.count > 2 ? Int(args[2])! : 16
var params: [UInt32] = [UInt32(w), args.count > 3 ? UInt32(args[3])! : 20000]
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(source: src, options: nil)
let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
let counter = dev.makeBuffer(length: 16, options: .storageModeShared)!
let out = dev.makeBuffer(length: w * h * 4, options: .storageModeShared)!
memset(counter.contents(), 0, 16)
let queue = dev.makeCommandQueue()!
for round in 0..<2 {   // the second round is warm
    memset(counter.contents(), 0, 16)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(counter, offset: 0, index: 0)
    enc.setBuffer(out, offset: 0, index: 1)
    enc.setBytes(&params, length: 8, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if round == 0 { continue }
    let t = out.contents().bindMemory(to: UInt32.self, capacity: w * h)
    var displaced = 0.0, maxDisplaced = 0
    for y in 0..<h {
        print((0..<w).map { String(format: "%4d", t[y * w + $0]) }.joined())
        for x in 0..<w {
            let d = abs(Int(t[y * w + x]) - (y * w + x))
            displaced += Double(d); maxDisplaced = max(maxDisplaced, d)
        }
    }
    print("grid \(w) x \(h): mean distance of a group's start ticket from its x-fastest index \(displaced / Double(w * h)), max \(maxDisplaced)")
}
