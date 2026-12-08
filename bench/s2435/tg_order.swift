// #2435: in which order does the GPU start the threadgroups of a dispatch? Each threadgroup (128 threads, as gemm_sg's) takes a ticket
// from an atomic counter when it starts, spins for a while (so that groups overlap as a GEMM's do) and stores the ticket at its grid
// position. Prints the ticket map of a W x H grid (x across) and how far the start order is from x-fastest row order.
// #2444: grids with a depth (one map per z), other threadgroup sizes, how far the order is from the start index
// (x * D + z) * H + y (y fastest, then z, then x) and how
// many threadgroups run at once (the tickets handed out between a group's start and its end).
// build / run: swiftc -O bench/s2435/tg_order.swift -o /tmp/tg_order && /tmp/tg_order 40 16 [spin = 20000] [depth = 1] [threads = 128] [--quiet]
import Foundation
import Metal

let src = """
#include <metal_stdlib>
using namespace metal;
struct P { uint w; uint spin; uint h; uint n; };
kernel void k(device atomic_uint* counter [[buffer(0)]], device uint* out [[buffer(1)]], constant P& p [[buffer(2)]],
              uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint ticket;
    if (tid == 0) ticket = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = float(tid);
    for (uint i = 0; i < p.spin; i++) s = s * 1.0001f + 0.5f;
    if (tid == 0) {
        uint i = (gid.z * p.h + gid.y) * p.w + gid.x;
        out[i] = ticket + (s < 0 ? 1u : 0u);
        out[p.n + i] = atomic_load_explicit(counter, memory_order_relaxed) - ticket;   // groups started up to this one's end
    }
}
"""
var args = CommandLine.arguments
let quiet = args.contains("--quiet")
args.removeAll { $0 == "--quiet" }
let w = args.count > 1 ? Int(args[1])! : 40, h = args.count > 2 ? Int(args[2])! : 16
let d = args.count > 4 ? Int(args[4])! : 1, threads = args.count > 5 ? Int(args[5])! : 128
let n = w * h * d
var params: [UInt32] = [UInt32(w), args.count > 3 ? UInt32(args[3])! : 20000, UInt32(h), UInt32(n)]
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(source: src, options: nil)
let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
let counter = dev.makeBuffer(length: 16, options: .storageModeShared)!
let out = dev.makeBuffer(length: n * 8, options: .storageModeShared)!
let queue = dev.makeCommandQueue()!
for round in 0..<2 {   // the second round is warm
    memset(counter.contents(), 0, 16)
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setBuffer(counter, offset: 0, index: 0)
    enc.setBuffer(out, offset: 0, index: 1)
    enc.setBytes(&params, length: 16, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: w, height: h, depth: d), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if round == 0 { continue }
    let t = out.contents().bindMemory(to: UInt32.self, capacity: 2 * n)
    var xFast = 0.0, maxX = 0, yFast = 0.0, maxY = 0, zFirst = 0.0, running = 0.0, maxRunning = 0
    for z in 0..<d {
        if d > 1 && !quiet { print("z = \(z)") }
        for y in 0..<h {
            if !quiet { print((0..<w).map { String(format: "%5d", t[(z * h + y) * w + $0]) }.joined()) }
            for x in 0..<w {
                let i = (z * h + y) * w + x, ticket = Int(t[i])
                let dx = abs(ticket - i), dy = abs(ticket - ((x * d + z) * h + y)), dz = abs(ticket - ((x * h + y) * d + z))
                xFast += Double(dx); maxX = max(maxX, dx); yFast += Double(dy); maxY = max(maxY, dy); zFirst += Double(dz)
                running += Double(t[n + i]); maxRunning = max(maxRunning, Int(t[n + i]))
            }
        }
    }
    let m = Double(n)
    print("grid \(w) x \(h)" + (d > 1 ? " x \(d)" : "") + ", \(threads) threads: mean distance of a group's start ticket from its x-fastest index \(xFast / m), max \(maxX)")
    print(String(format: "  from the start index (x * D + z) * H + y: mean %.1f, max %d", yFast / m, maxY)
        + (d > 1 ? String(format: "; from (x * H + y) * D + z: mean %.1f", zFirst / m) : ""))
    print(String(format: "  groups started between a group's start and its end: mean %.1f, max %d", running / m, maxRunning))
}
