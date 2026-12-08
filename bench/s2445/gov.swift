// #2445: which GPU performance state does the M6's governor choose for which load, and what does the state change? Two synthetic
// kernels over the same thread grid, run in phases beside `gpu_power <ms> --states` (bench/s2435), joined by gov_join.py:
//   stream   every thread sums its slice of a 1 GiB buffer (WORDS 32-bit words per thread): bound by memory, as a decode step's weight
//            matvecs and its attention over the cached keys. streamW<k> adds k dependent multiply-adds per word.
//   alu      every thread runs a dependent multiply-add chain and reads no memory: bound by the GPU's clock.
// Submission patterns:
//   sus      one command buffer of DISPATCHES (4) dispatches, waited for, then the next (a decode step: ~0.1 ms of host between)
//   ahead    the next command buffer is committed before the previous one is waited for (the queue is never empty)
//   burst<p> one dispatch over 1 / SLICES (16) of the buffer per command buffer, then the host spins so that the GPU is busy p % of the
//            time (the per-launch profile's pattern: sub-ms launches with a host wait after each; a sleeping host of 10+ ms lets the
//            GPU power down, and the next command buffer then starts ~100 ms late)
//   gap<us>  as sus with <us> microseconds of host spinning between command buffers
// build / run: swiftc -O bench/s2445/gov.swift -o /tmp/gov && /tmp/gov <seconds per phase> <kernel>:<pattern> ...
//   e.g. /tmp/gov 4 stream:sus alu:sus stream:burst40 stream:ahead streamW4:sus
// Per phase one line: name, start / end on the uptime clock (ms, gpu_power's clock), dispatches, GPU ms per dispatch (median, min) and
// for stream kernels GB/s at the median.
import Foundation
import Metal

let src = """
#include <metal_stdlib>
using namespace metal;
struct P { uint per; uint work; uint first; };
kernel void stream(device const uint* w [[buffer(0)]], device float* out [[buffer(1)]], constant P& p [[buffer(2)]],
                   uint3 gid [[thread_position_in_grid]]) {
    const device uint* at = w + (p.first + gid.x) * p.per;
    float acc = 0;
    for (uint i = 0; i < p.per; i += 4) {
        uint4 v = uint4(at[i], at[i + 1], at[i + 2], at[i + 3]);
        float4 x = float4(v & 0xffffu) * 1.0e-5f;
        for (uint k = 0; k < p.work; k++) x = fma(x, float4(1.0001f), float4(0.5f));
        acc += x.x + x.y + x.z + x.w;
    }
    out[gid.x] = acc;
}
kernel void alu(device const uint* w [[buffer(0)]], device float* out [[buffer(1)]], constant P& p [[buffer(2)]],
                uint3 gid [[thread_position_in_grid]]) {
    float4 x = float4(float(gid.x & 255u));
    for (uint i = 0; i < p.per; i++) x = fma(x, float4(1.0001f), float4(0.5f));
    out[gid.x] = x.x + x.y + x.z + x.w;
}
"""

let args = CommandLine.arguments
guard args.count >= 3, let seconds = Double(args[1]) else {
    print("usage: gov <seconds per phase> <kernel>:<pattern> ...   (see the header)")
    exit(1)
}
let env = ProcessInfo.processInfo.environment
let words = Int(env["WORDS"] ?? "") ?? 1024          // 32-bit words per thread of the stream kernel
let dispatches = Int(env["DISPATCHES"] ?? "") ?? 4   // per command buffer in sus / ahead / gap
let slices = Int(env["SLICES"] ?? "") ?? 16          // a burst dispatch covers 1 / SLICES of the buffer (or of the alu grid)
let bytes = 1 << 30
let threads = bytes / 4 / words

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let library = try! device.makeLibrary(source: src, options: nil)
let streamPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "stream")!)
let aluPipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "alu")!)
let weights = device.makeBuffer(length: bytes, options: .storageModeShared)!
let fill = weights.contents().bindMemory(to: UInt32.self, capacity: bytes / 4)
for i in 0..<(bytes / 4) { fill[i] = UInt32(truncatingIfNeeded: i &* 2654435761) }
let out = device.makeBuffer(length: threads * 4, options: .storageModeShared)!

func spin(_ seconds: Double) {
    let until = ProcessInfo.processInfo.systemUptime + seconds
    while ProcessInfo.processInfo.systemUptime < until {}
}

func commandBuffer(_ pipeline: MTLComputePipelineState, per: Int, work: Int, count: Int, slice: Int = -1) -> MTLCommandBuffer {
    let width = slice < 0 ? threads : threads / slices
    var p = (UInt32(per), UInt32(work), UInt32(slice < 0 ? 0 : (slice % slices) * width))
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    enc.setBuffer(weights, offset: 0, index: 0)
    enc.setBuffer(out, offset: 0, index: 1)
    enc.setBytes(&p, length: 12, index: 2)
    for _ in 0..<count {
        enc.dispatchThreads(MTLSize(width: width, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }
    enc.endEncoding()
    cb.commit()
    return cb
}

func gpuMs(_ cb: MTLCommandBuffer) -> Double {
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000
}

// The clock-bound kernel's chain length: a dispatch as long as a stream dispatch (measured once, from whatever state the GPU is in).
var aluPer = 4096
do {
    let streamMs = (0..<3).map { _ in gpuMs(commandBuffer(streamPipeline, per: words, work: 0, count: 1)) }.min()!
    let aluMs = (0..<3).map { _ in gpuMs(commandBuffer(aluPipeline, per: aluPer, work: 0, count: 1)) }.min()!
    aluPer = max(16, Int(Double(aluPer) * streamMs / aluMs))
    print(String(format: "# 1 GiB, %d threads of %d words; stream dispatch %.2f ms; alu chain %d steps per thread", threads, words, streamMs, aluPer))
}

for phase in args[2...] {
    let parts = phase.split(separator: ":").map(String.init)
    let kernel = parts[0], pattern = parts.count > 1 ? parts[1] : "sus"
    let isAlu = kernel == "alu"
    let work = kernel.hasPrefix("streamW") ? Int(kernel.dropFirst(7)) ?? 0 : 0
    let pipeline = isAlu ? aluPipeline : streamPipeline
    let per = isAlu ? aluPer : words
    var times: [Double] = []          // GPU ms per dispatch
    var idle: [Double] = []           // GPU idle before a command buffer, ms
    var lastEnd = 0.0
    let start = ProcessInfo.processInfo.systemUptime
    func record(_ cb: MTLCommandBuffer, _ count: Int) {
        times.append(gpuMs(cb) / Double(count))
        if lastEnd > 0 { idle.append((cb.gpuStartTime - lastEnd) * 1000) }
        lastEnd = cb.gpuEndTime
    }
    if pattern == "ahead" {
        var previous = commandBuffer(pipeline, per: per, work: work, count: dispatches)
        while ProcessInfo.processInfo.systemUptime - start < seconds {
            let next = commandBuffer(pipeline, per: per, work: work, count: dispatches)
            record(previous, dispatches)
            previous = next
        }
        record(previous, dispatches)
    } else if pattern.hasPrefix("burst") {
        let duty = (Double(pattern.dropFirst(5)) ?? 40) / 100
        while ProcessInfo.processInfo.systemUptime - start < seconds {
            let cb = commandBuffer(pipeline, per: per, work: work, count: 1, slice: times.count)
            record(cb, 1)
            times[times.count - 1] *= Double(slices)   // per whole grid, as the other patterns report it
            spin(times.last! / Double(slices) / 1000 * (1 - duty) / duty)
        }
    } else {
        let gap = pattern.hasPrefix("gap") ? (Double(pattern.dropFirst(3)) ?? 0) / 1e6 : 0
        while ProcessInfo.processInfo.systemUptime - start < seconds {
            record(commandBuffer(pipeline, per: per, work: work, count: dispatches), dispatches)
            if gap > 0 { spin(gap) }
        }
    }
    let end = ProcessInfo.processInfo.systemUptime
    let settled = Array(times.dropFirst(times.count / 4)).sorted()   // the first quarter is the governor's transition
    let median = settled[settled.count / 2]
    let meanIdle = idle.isEmpty ? 0 : idle.reduce(0, +) / Double(idle.count)
    let rate = isAlu ? "" : String(format: " %.0f GB/s", Double(bytes) / 1e9 / (median / 1000))
    print(String(format: "phase %@ %.1f %.1f dispatches %d ms/dispatch median %.3f min %.3f first %.3f idle %.3f%@",
                 phase, start * 1000, end * 1000, times.count * (pattern.hasPrefix("burst") ? 1 : dispatches), median, settled[0], times[0], meanIdle, rate))
}
