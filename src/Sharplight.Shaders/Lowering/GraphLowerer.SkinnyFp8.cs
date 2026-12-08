using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// True when the skinny GEMM's batches of block-scaled E4M3 <paramref name="weights"/> (at most <paramref name="maxRows"/> rows, all within one
    /// 8-token fragment) run on the register-streaming FP8 decode GEMM (<c>gemm_fp8_decode.cu</c>, one token fragment) over E4M3 rows of x
    /// instead of <c>gemm_sk</c> over an f16 copy (#2193): the hand-written FP8 GEMM's grouped weights (<see cref="UseNativeFp8Gemm"/>) where the
    /// streaming kernel applies (<see cref="UseFp8DecodeKernel"/>), a single matrix, or a gate / up pair with the CUDA C++ form of its
    /// epilogue (<paramref name="cudaEpilogue"/>). The 9-16-row batches already ran there (#1109); below 9 rows the skinny GEMM read the
    /// weights at 1.2-1.4 TB/s on the RTX PRO 6000, the FP8 decode GEMM at 1.4-1.6 (Qwen3.8-27B-FP8 at 4 rows, µs per launch: gate / up
    /// [5120 → 2 x 17408] 125.6 → 115, down 62.5 → 59, in-projection [5120 → 10240] / [5120 → 6144] 38.5 / 30.5 → 35 / 22, q [5120 → 12288]
    /// 51.6 → 43, k / v [5120 → 1024] 11.7 → 6; docs/benchmarks/2193.md). Like the decode form from 9 rows, the activations are E4M3 with one
    /// f32 scale per 128 values (quantize_fp8); the single rows keep the matvec over f32 x. <c>SHARPLIGHT_FP8_SKINNY_DECODE=0</c> keeps
    /// <c>gemm_sk</c>.
    /// </summary>
    private bool SkinnyFp8Decode(TensorRef[] weights, long n, long k, string? cudaEpilogue, long maxRows)
        => (DiagnosticSwitches.Fp8SkinnyDecode ?? true) && maxRows <= 8 && (weights.Length == 1 || (weights.Length == 2 && cudaEpilogue is not null))
           && weights.All(w => w.Type == weights[0].Type && w.Rank == 2 && w.Shape[0] == n && w.Shape[1] == k)
           && UseNativeFp8Gemm(weights[0].Type, n, k) && UseFp8DecodeKernel(n, k);

    /// <summary>
    /// Emits the FP8 decode GEMM launch of <see cref="SkinnyFp8Decode"/> for batches of <paramref name="minRows"/> to <paramref name="maxRows"/>
    /// rows: the E4M3 rows <paramref name="quantized"/> of x times one matrix, or both of a gate / up pair stored through
    /// <paramref name="cudaEpilogue"/>, into <paramref name="y"/> (row stride <c>Y_STRIDE</c> of <paramref name="baseMacros"/>).
    /// </summary>
    private void EmitSkinnyFp8Decode(string label, Node[] nodes, TensorRef quantized, TensorRef x, long rowsPerLead, TensorRef[] weights, TensorRef y,
        long n, long k, Dictionary<string, string> baseMacros, string? cudaEpilogue, long minRows, long maxRows)
    {
        Func<Bindings, long> rows = b => Rows(b, x) * rowsPerLead;
        var extra = new Dictionary<string, string> { ["Y_STRIDE"] = baseMacros["Y_STRIDE"] };
        var variant = Fp8DecodeVariant(n, k, weights.Length > 1 ? cudaEpilogue : null, 1, b => rows(b) >= minRows && rows(b) <= maxRows, extra);
        Emit($"{label} fp8 decode", nodes, [variant], [Pointer(quantized), .. weights.Select(Pointer), Pointer(y), TokenArg(x, rowsPerLead)],
            [quantized, .. weights], [y]);
    }

    /// <summary>
    /// The configuration of a one-fragment launch of <c>gemm_fp8_decode.cu</c> (at most 8 rows) that streams its weights through the warps'
    /// cp.async rings (<c>F8D_SMEM</c>, #2193): two weight fragments per warp (dual: 16 outputs of both matrices), K split over 4 warps per block,
    /// stages of 2 K blocks (256 contiguous bytes of each row per copy instruction), 2 stages; null where K does not split into such stages or
    /// the ring does not fit the device's shared memory. The best or within 1 % of the best of 2-8 warps, 1-4 K blocks per stage and 2-4
    /// stages for every Qwen3.8-27B shape at 4 rows on the RTX PRO 6000 (bench/s84_fp8dec, back to back over weight copies; against the
    /// register loads of <see cref="Fp8DecodeConfig"/>: gate / up 117.0 → 115.6 µs, down 59.3 → 58.6, k / v [5120 → 1024] 9.5 → 6.1, the rest
    /// within ±0.5 µs). <c>SHARPLIGHT_FP8_DECODE_STREAM=0</c> keeps the register loads.
    /// </summary>
    private (int Fragments, int Split, int StageBlocks, int Stages, int SharedBytes)? Fp8DecodeStreamed(long k)
    {
        const int fragments = 2, split = 4, stageBlocks = 2, stages = 2;
        if (!(DiagnosticSwitches.Fp8DecodeStream ?? true) || k % (128 * split * stageBlocks) != 0)
        {
            return null;
        }

        int stageBytes = fragments * 16 * (stageBlocks * 128 + 64) + stageBlocks * fragments * 64;
        int ring = split * stages * stageBytes;
        // The K split's partial sums (static shared memory beside the ring): (split - 1) x fragments x 4 floats x 32 lanes.
        int partials = (split - 1) * fragments * 4 * 32 * 4;
        return ring + partials <= _opt.MaxSharedMemory ? (fragments, split, stageBlocks, stages, ring) : null;
    }
}
