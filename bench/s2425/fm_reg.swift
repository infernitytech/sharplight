// #2425: the register form of Sharplight's fm (attention.slang FMT_REG, sl_fmr_run) run on its own, with the helper taken from
// attention.slang's prelude: a causal pass of 2,048 query rows over <keys> - 2,048 cached keys, 16 heads of 128, f32 queries, f16 K / V,
// checked against f64 on a few rows. Prints the time per query-key pair.
// Build and run on a Metal 4 Mac (from the repository root):
//   swiftc -O bench/s2425/fm_reg.swift -o /tmp/fm_reg && python3 tools/gpu_lock.py -- /tmp/fm_reg 10240 [more key counts]
// Edit the prelude in attention.slang (or a copy named by FM_REG_SLANG) to measure a variant: the helper's shape decides its speed.
import Foundation
import Metal

let slangPath = ProcessInfo.processInfo.environment["FM_REG_SLANG"] ?? "src/Sharplight.Shaders/Kernels/attention.slang"
let slang = try! String(contentsOfFile: slangPath, encoding: .utf8)
let open = slang.range(of: "#define FMR_PRELUDE R\"(")!
let close = slang.range(of: ")\"", range: open.upperBound..<slang.endIndex)!
let prelude = String(slang[open.upperBound..<close.lowerBound])
func kernel(_ keysPerTile: Int, _ groups: Int) -> String { return """
#include <metal_stdlib>
using namespace metal;
\(prelude)
struct Prm { int H, qL, kL, nPast; float scale; };
[[kernel, max_total_threads_per_threadgroup(\(groups * 32))]] void attn(const device float* Q [[buffer(0)]], const device half* K [[buffer(1)]],
    const device half* V [[buffer(2)]], device float* O [[buffer(3)]], constant Prm& p [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]) {
  metal::array<half, 64> qn; metal::array<float, \(keysPerTile / 2)> sn; metal::array<float, 64> an;
  const int t0 = gid.x * \(groups * 16);
  const int rows = min(\(groups * 16), p.qL - t0);
  sl_fmr_run(Q + size_t(gid.y) * p.qL * 128 + size_t(t0) * 128, 128, rows, K + size_t(gid.y) * p.kL * 128, 128, V + size_t(gid.y) * p.kL * 128, 128,
      p.nPast + t0 + rows, p.nPast + t0 + 1, int(sg), p.scale, 4.0f, 10 * 0.6931471805599453f, 0, 0.0f, O + size_t(gid.y) * p.qL * 128 + size_t(t0) * 128, 128,
      0, (device half*)O, 0, qn, sn, an);   // f32 queries and output rows (no FMR_QH / FMR_OH, #2426)
}
"""}
let dev = MTLCreateSystemDefaultDevice()!
let H = 16, QL = 2048, D = 128
struct Prm { var H: Int32, qL: Int32, kL: Int32, nPast: Int32; var scale: Float }
let scale: Float = 1 / 11.3137
let queue = dev.makeCommandQueue()!
for arg in CommandLine.arguments.dropFirst() {
  let KL = Int(arg)!, nPast = KL - QL
  var seed: UInt32 = 12345
  func rnd() -> Float { seed = seed &* 1664525 &+ 1013904223; return Float(seed >> 8) / Float(1 << 24) - 0.5 }
  let bq = dev.makeBuffer(length: H * QL * D * 4, options: .storageModeShared)!
  let bk = dev.makeBuffer(length: H * KL * D * 2, options: .storageModeShared)!, bv = dev.makeBuffer(length: H * KL * D * 2, options: .storageModeShared)!
  let bo = dev.makeBuffer(length: H * QL * D * 4, options: .storageModeShared)!
  let pq = bq.contents().bindMemory(to: Float.self, capacity: H * QL * D)
  let pk = bk.contents().bindMemory(to: Float16.self, capacity: H * KL * D), pv = bv.contents().bindMemory(to: Float16.self, capacity: H * KL * D)
  for i in 0..<(H * QL * D) { pq[i] = rnd() * 6 }
  for i in 0..<(H * KL * D) { pk[i] = Float16(rnd() * 6); pv[i] = Float16(rnd() * 2) }
  let po = bo.contents().bindMemory(to: Float.self, capacity: H * QL * D)
  func reference(_ h: Int, _ t: Int) -> [Float] {
    var s = [Double](repeating: 0, count: nPast + t + 1)
    for j in 0...(nPast + t) { var a = 0.0; for d in 0..<D { a += Double(Float(Float16(pq[(h * QL + t) * D + d] * scale))) * Double(pk[(h * KL + j) * D + d]) }; s[j] = a }
    let mx = s.max()!; var sum = 0.0; var o = [Double](repeating: 0, count: D)
    for j in 0...(nPast + t) { let e = exp(s[j] - mx); sum += e; for d in 0..<D { o[d] += e * Double(pv[(h * KL + j) * D + d]) } }
    return o.map { Float($0 / sum) }
  }
  for (keysPerTile, groups) in [(64, 4), (32, 4), (64, 8)] {
    let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
    do {
      let lib = try dev.makeLibrary(source: kernel(keysPerTile, groups), options: opts)
      let pipeline = try dev.makeComputePipelineState(function: lib.makeFunction(name: "attn")!)
      var prm = Prm(H: Int32(H), qL: Int32(QL), kL: Int32(KL), nPast: Int32(nPast), scale: scale)
      var best = 1e9
      for _ in 0..<16 {   // short launches on a cold GPU run up to 3x slower: the best of many
        let cb = queue.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipeline)
        e.setBuffer(bq, offset: 0, index: 0); e.setBuffer(bk, offset: 0, index: 1); e.setBuffer(bv, offset: 0, index: 2); e.setBuffer(bo, offset: 0, index: 3)
        e.setBytes(&prm, length: MemoryLayout<Prm>.stride, index: 4)
        // 32 x groups threads: as 32 * groups x 1 the same kernel ran up to 2x slower.
        e.dispatchThreadgroups(MTLSize(width: QL / (groups * 16), height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: groups, depth: 1))
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        best = min(best, cb.gpuEndTime - cb.gpuStartTime)
      }
      var err: Float = 0
      for (h, t) in [(0, 0), (3, 17), (15, 2047), (7, 1000), (9, 31), (1, 48)] { let r = reference(h, t); for d in 0..<D { err = max(err, abs(r[d] - po[(h * QL + t) * D + d])) } }
      let pairs = Double(H * QL) * (Double(nPast) + Double(QL) / 2)
      print(String(format: "%d keys, %d-key tiles, %d SIMD-groups: %.2f ms, %.1f ps per pair, max error %.1e", KL, keysPerTile, groups, best * 1e3, best / pairs * 1e12, err))
    } catch { print("\(KL) keys, \(keysPerTile)-key tiles: \(error)".prefix(600)) }
  }
}
