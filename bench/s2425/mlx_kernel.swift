// #2425: MLX's full-attention kernel (steel_attention_nax.h, MLX 0.32.4) run on its own: 2,048 query rows x <keys> keys x 16 heads of 128,
// f16, no mask. Prints the time per query-key pair for a few tiles.
// Build and run on a Metal 4 Mac:
//   python3 bench/s2425/mlx_flatten.py /tmp/mlxattn.metal && swiftc -O bench/s2425/mlx_kernel.swift -o /tmp/mlx_kernel
//   python3 tools/gpu_lock.py -- /tmp/mlx_kernel /tmp/mlxattn.metal 10240
// MLX's kernel multiplies with reduced_precision = true and an f32 probability operand; "f16 P, full precision" below is the same loop
// with the probabilities converted to f16 and reduced_precision = false (the arithmetic of Sharplight's fm).
import Foundation
import Metal

let dev = MTLCreateSystemDefaultDevice()!
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let stock = try! String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let H = 16, QL = 2048, D = 128
let KL = Int(CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "10240")!
struct AttnParams {
  var B: Int32, H: Int32, D: Int32, qL: Int32, kL: Int32, gqa: Int32; var scale: Float
  var NQ: Int32, NK: Int32, NQa: Int32, NKa: Int32, qLrem: Int32, kLrem: Int32, qLoff: Int32
  var qs: (Int64, Int64, Int64), ks: (Int64, Int64, Int64), vs: (Int64, Int64, Int64), os: (Int64, Int64, Int64)
}
func halfBuffer(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float16.self, capacity: n)
  var s: UInt32 = 12345
  for i in 0..<n { s = s &* 1664525 &+ 1013904223; p[i] = Float16(Float(s >> 8) / Float(1 << 24) * 2 - 1) }
  return b
}
// The P·V product with f16 probabilities and both products at full precision.
func fullPrecision(_ source: String) -> String {
  let call = "otile_t::NAXFrag_t::mma(\n              Otile.frag_at(iq, id),\n              Otile.frag_at(iq, id + 1),\n              Stile.frag_at(iq, ik),"
  let half = "metal::vec<half, 8> ph = metal::vec<half, 8>(Stile.frag_at(iq, ik));\n          otile_t::NAXFrag_t::mma(\n              Otile.frag_at(iq, id),\n              Otile.frag_at(iq, id + 1),\n              ph,"
  precondition(source.contains(call), "steel_attention_nax.h changed: adapt the P·V call")
  var s = source.replacingOccurrences(of: call, with: half)
  s = s.replacingOccurrences(of: "transpose_b,\n        true,\n        mpp", with: "transpose_b,\n        false,\n        mpp")
  return s
}
let bq = halfBuffer(H * QL * D), bk = halfBuffer(H * KL * D), bv = halfBuffer(H * KL * D)
let bo = dev.makeBuffer(length: H * QL * D * 2, options: .storageModeShared)!
let queue = dev.makeCommandQueue()!
for (label, base) in [("MLX 0.32.4", stock), ("f16 P, full precision", fullPrecision(stock))] {
  for (BQ, BK, WM) in [(64, 32, 4), (64, 64, 4), (128, 32, 8), (128, 64, 8)] {
    let type = "attention_nax<half, \(BQ), \(BK), 128, 128, \(WM), 1, float, float>"
    let src = base + "\ntemplate [[host_name(\"attn\")]] [[kernel]] decltype(\(type)) \(type);\n"
    do {
      let lib = try dev.makeLibrary(source: src, options: opts)
      let constants = MTLFunctionConstantValues()
      var yes = true, no = false
      constants.setConstantValue(&yes, type: .bool, index: 200); constants.setConstantValue(&yes, type: .bool, index: 201)   // align_Q, align_K
      for i in 300...303 { constants.setConstantValue(&no, type: .bool, index: i) }                                          // mask, causal, sinks, lse
      let pipeline = try dev.makeComputePipelineState(function: try lib.makeFunction(name: "attn", constantValues: constants))
      var prm = AttnParams(B: 1, H: Int32(H), D: Int32(D), qL: Int32(QL), kL: Int32(KL), gqa: 1, scale: 1 / 11.3137,
        NQ: Int32(QL / BQ), NK: Int32(KL / BK), NQa: Int32(QL / BQ), NKa: Int32(KL / BK), qLrem: 0, kLrem: 0, qLoff: 0,
        qs: (Int64(H * QL * D), Int64(QL * D), Int64(D)), ks: (Int64(H * KL * D), Int64(KL * D), Int64(D)),
        vs: (Int64(H * KL * D), Int64(KL * D), Int64(D)), os: (Int64(H * QL * D), Int64(QL * D), Int64(D)))
      var best = 1e9
      for _ in 0..<16 {   // short launches on a cold GPU run up to 3x slower: the best of many
        let cb = queue.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipeline)
        e.setBuffer(bq, offset: 0, index: 0); e.setBuffer(bk, offset: 0, index: 1); e.setBuffer(bv, offset: 0, index: 2); e.setBuffer(bo, offset: 0, index: 3)
        e.setBytes(&prm, length: MemoryLayout<AttnParams>.stride, index: 4)
        e.dispatchThreadgroups(MTLSize(width: QL / BQ, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: WM, depth: 1))
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        best = min(best, cb.gpuEndTime - cb.gpuStartTime)
      }
      let pairs = Double(H * QL * KL)
      print(String(format: "%@, %d queries x %d keys, %d SIMD-groups: %.2f ms, %.1f ps per pair, %.2f TFLOPS over both products", label, BQ, BK, WM, best * 1e3, best / pairs * 1e12, 4.0 * pairs * 128 / best / 1e12))
    } catch { print("\(label) \(BQ) x \(BK): \(error)".prefix(600)) }
  }
}
