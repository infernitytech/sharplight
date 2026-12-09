// #2465: the GPU power of one decode launch class. Runs one of Sharplight's own Metal kernels (the MSL that SHARPLIGHT_MTL_DUMP_SOURCE=dir
// writes for a model) alone in a sustained loop of decode-like command buffers (LAUNCHES dispatches, waited for, then the next), beside
// `gpu_power <ms> --states` (bench/s2435); bench/s2445/gov_join.py joins the phases with the power log.
// build / run: swiftc -O bench/s2465/klass.swift -o $S/klass && $S/klass <seconds per phase> <phase> ...
//   phase = <label>@<file.metal>@<threadgroups>@<launches per command buffer>@<field>,<field>,...
//   field (in the order of the kernel's Params struct): f32:<values> (a float buffer, random in [-1, 1)), g64:<rows>x<K> (a q4_1_g64
//         weight: 36-byte blocks of 64 values, f16 scale 1/64 and offset -1/8, random codes), q4k:<rows>x<K> / q6k:<rows>x<K> (ggml
//         Q4_K / Q6_K weights, #2474: 144- / 210-byte super-blocks of 256 values, f16 d 1/1024 (Q4_K: dmin 1/1024 too), random scales
//         and codes; q5k: ggml Q5_K, 176-byte super-blocks, #2476; q8g / q6g: q8_1_g64 / q6_1_g64 weights, #2486: 68- / 52-byte blocks of 64
//         values, f16 scale 1/1024 / 1/256 and offset -1/8, random codes), f16:<values> (random halves in [-1, 1), counted as the launch's bytes: an f16 K / V cache, #2473), zero:<bytes>,
//         u32s:<v>/<v>/... (a buffer of these words, e.g. the attention's run-time table), u32:<value> (a scalar)
//   threadgroups: a count, or <x>x<y>x<z> for a 3-D grid (decode attention: workgroups per key range x rows x key ranges)
//   e.g. gateup@matmul_dual_matvec_sk_86562abf9580.metal@9728@36@f32:2560,g64:9728x2560,g64:9728x2560,f32:9728,u32:1
// The threads per threadgroup come from the file's first line ("// sharplight-threads: 256 1 1"), the entry point from its [[kernel]].
// Every launch of a command buffer reads another copy of the buffers (COPIES, default 4), as a step's layers read different weights.
// Per phase one line as bench/s2445/gov.swift prints it: label, start / end on the uptime clock (ms), dispatches, GPU ms per
// dispatch (median, min, first), GPU idle between command buffers, and GB/s over the weight bytes of a launch.
import Foundation
import Metal

let args = CommandLine.arguments
guard args.count >= 3, let seconds = Double(args[1]) else {
    print("usage: klass <seconds per phase> <label>@<file.metal>@<threadgroups>@<launches>@<fields> ...   (see the header)")
    exit(1)
}
let copies = Int(ProcessInfo.processInfo.environment["COPIES"] ?? "") ?? 4
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
var seed: UInt64 = 0x2465

func next() -> UInt32 {
    seed = seed &* 6364136223846793005 &+ 1442695040888963407
    return UInt32(truncatingIfNeeded: seed >> 33)
}

for phase in args[2...] {
    let parts = phase.split(separator: "@").map(String.init)
    // Threadgroups: a count (grid x) or <x>x<y>x<z> (#2473: decode attention's grid is KV-head groups x rows x key ranges).
    let grid = parts.count == 5 ? parts[2].split(separator: "x").compactMap { Int($0) } : []
    guard parts.count == 5, grid.count == 1 || grid.count == 3, let launches = Int(parts[3]) else {
        print("bad phase \(phase)")
        exit(1)
    }
    let groups = MTLSize(width: grid[0], height: grid.count == 3 ? grid[1] : 1, depth: grid.count == 3 ? grid[2] : 1)
    let source = try! String(contentsOfFile: parts[1], encoding: .utf8)
    let first = source.split(separator: "\n", maxSplits: 1)[0].split(separator: " ")
    let threads = MTLSize(width: Int(first[2])!, height: Int(first[3])!, depth: Int(first[4])!)
    let entry = String(source.components(separatedBy: "[[kernel]] void ")[1].split(separator: "(")[0])
    let pipeline = try! device.makeComputePipelineState(function: device.makeLibrary(source: source, options: nil).makeFunction(name: entry)!)
    var weightBytes = 0
    var resources: [MTLBuffer] = []
    var params: [MTLBuffer] = []
    for copy in 0..<copies {
        var block = [UInt8]()
        for field in parts[4].split(separator: ",") {
            let kv = field.split(separator: ":").map(String.init)
            if kv[0] == "u32" {
                while block.count % 4 != 0 { block.append(0) }
                withUnsafeBytes(of: UInt32(kv[1])!) { block.append(contentsOf: $0) }
                continue
            }
            var length = 0
            // Bytes per block and values per block of the weight kinds.
            let weightKinds = ["g64": (36, 64), "q4k": (144, 256), "q5k": (176, 256), "q6k": (210, 256), "q8g": (68, 64), "q6g": (52, 64)]
            if let (blockBytes, blockValues) = weightKinds[kv[0]] {
                let dims = kv[1].split(separator: "x").map { Int($0)! }
                length = dims[0] * dims[1] / blockValues * blockBytes
                if copy == 0 { weightBytes += length }
            } else if kv[0] == "f16" {
                length = Int(kv[1])! * 2
                if copy == 0 { weightBytes += length }
            } else if kv[0] == "u32s" {
                length = kv[1].split(separator: "/").count * 4
            } else {
                length = Int(kv[1])! * (kv[0] == "f32" ? 4 : 1)
            }
            let buffer = device.makeBuffer(length: length + 64, options: .storageModeShared)!
            let words = buffer.contents().bindMemory(to: UInt32.self, capacity: length / 4)
            if kv[0] == "g64" {
                for b in 0..<(length / 36) {
                    words[b * 9] = 0xB000_2400   // f16 scale 1 / 64, offset -1 / 8
                    for i in 1..<9 { words[b * 9 + i] = next() &* 2654435761 }
                }
            } else if kv[0] == "q8g" || kv[0] == "q6g" {
                // #2486: f16 scale 1 / 1024 (8-bit) or 1 / 256 (6-bit), offset -1 / 8, random codes.
                let blockWords = kv[0] == "q8g" ? 17 : 13
                for b in 0..<(length / (4 * blockWords)) {
                    words[b * blockWords] = kv[0] == "q8g" ? 0xB000_1400 : 0xB000_1C00
                    for i in 1..<blockWords { words[b * blockWords + i] = next() &* 2654435761 }
                }
            } else if kv[0] == "q4k" || kv[0] == "q5k" || kv[0] == "q6k" {
                // Random bytes are valid scales and codes; the f16 block scales (Q4_K / Q5_K: d and dmin at bytes 0 and 2, Q6_K: d at byte 208) are 1 / 1024.
                let bytes = buffer.contents().bindMemory(to: UInt8.self, capacity: length)
                for i in 0..<((length + 3) / 4) { words[i] = next() &* 2654435761 }
                let blockBytes = weightKinds[kv[0]]!.0
                for b in 0..<(length / blockBytes) {
                    for at in (kv[0] == "q6k" ? [208] : [0, 2]) {
                        bytes[b * blockBytes + at] = 0x00
                        bytes[b * blockBytes + at + 1] = 0x14
                    }
                }
            } else if kv[0] == "f16" {
                // Random halves in [-1, 1): sign, exponent 2^-4 ... 2^-1, random mantissa.
                let halves = buffer.contents().bindMemory(to: UInt16.self, capacity: length / 2)
                for i in 0..<(length / 2) {
                    let r = next()
                    halves[i] = UInt16(truncatingIfNeeded: (r & 0x8000) | ((11 + (r >> 16) % 4) << 10) | (r & 0x3ff))
                }
            } else if kv[0] == "u32s" {
                for (i, v) in kv[1].split(separator: "/").enumerated() { words[i] = UInt32(v)! }
            } else if kv[0] == "f32" {
                let floats = buffer.contents().bindMemory(to: Float.self, capacity: length / 4)
                for i in 0..<(length / 4) { floats[i] = Float(next() & 0xffff) / 32768 - 1 }
            }
            resources.append(buffer)
            while block.count % 8 != 0 { block.append(0) }
            withUnsafeBytes(of: buffer.gpuAddress) { block.append(contentsOf: $0) }
        }
        while block.count % 8 != 0 { block.append(0) }
        params.append(device.makeBuffer(bytes: block, length: block.count, options: .storageModeShared)!)
    }

    func commandBuffer() -> MTLCommandBuffer {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.useResources(resources, usage: [.read, .write])
        for i in 0..<launches {
            enc.setBuffer(params[i % copies], offset: 0, index: 0)
            enc.dispatchThreadgroups(groups, threadsPerThreadgroup: threads)
        }
        enc.endEncoding()
        cb.commit()
        return cb
    }

    var times: [Double] = []
    var idle: [Double] = []
    var lastEnd = 0.0
    let start = ProcessInfo.processInfo.systemUptime
    while ProcessInfo.processInfo.systemUptime - start < seconds {
        let cb = commandBuffer()
        cb.waitUntilCompleted()
        if let error = cb.error {
            print("phase \(parts[0]) failed: \(error)")
            exit(1)
        }
        times.append((cb.gpuEndTime - cb.gpuStartTime) * 1000 / Double(launches))
        if lastEnd > 0 { idle.append((cb.gpuStartTime - lastEnd) * 1000) }
        lastEnd = cb.gpuEndTime
    }
    let end = ProcessInfo.processInfo.systemUptime
    let settled = Array(times.dropFirst(times.count / 4)).sorted()   // the first quarter is the governor's transition
    let median = settled[settled.count / 2]
    let meanIdle = idle.isEmpty ? 0 : idle.reduce(0, +) / Double(idle.count)
    let rate = weightBytes == 0 ? "" : String(format: " %.0f GB/s", Double(weightBytes) / 1e9 / (median / 1000))
    print(String(format: "phase %@ %.1f %.1f dispatches %d ms/dispatch median %.4f min %.4f first %.4f idle %.3f%@",
                 parts[0], start * 1000, end * 1000, times.count * launches, median, settled[0], times[0], meanIdle, rate))
}
