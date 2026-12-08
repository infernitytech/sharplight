using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>The stream-K partials of the FP4 GEMM (<see cref="Fp4StreamKArgs"/>), grown to the largest grid.</summary>
    private BufferDecl? _fp4StreamKScratch;

    /// <summary>The stream-K flags of the FP4 GEMM (<see cref="Fp4StreamKArgs"/>): zero when created, and every launch leaves them zero.</summary>
    private BufferDecl? _fp4StreamKFlags;

    /// <summary>Computing warps of the FP4 GEMM's tensor-copy tiles (<c>F4_CWARPS</c>: 2 x 4 or 4 x 2): one stream-K flag each per block.</summary>
    private const int Fp4StreamKWarps = 8;

    /// <summary>Accumulators of the largest FP4 GEMM tile with the stream-K tail (256 x 128): one f32 partial per block.</summary>
    private const int Fp4StreamKTileOutputs = 256 * 128;

    /// <summary>Whole-tile rounds up to which the FP4 GEMM splits its last tiles (<c>F4_SKROUNDS</c> of gemm_fp4_native.cu).</summary>
    private const long Fp4StreamKRounds = 10;

    /// <summary>Percentage of idle blocks in the last round from which the FP4 GEMM splits its last tiles (<c>F4_SKIDLE</c>).</summary>
    private const long Fp4StreamKIdle = 30;

    /// <summary>
    /// Rounds a split adds to the wide tile's tiles / blocks (<see cref="Fp4Rounds"/>): the partials' stores and loads and the tail's wait.
    /// Measured (#1986, docs/benchmarks/1986.md), 256-row tile at 2,048 rows, sustained µs over one whole round: RTX 5090 o / down / q / k / v
    /// 0.32 / 0.28 / 0.41, RTX PRO 6000 Max-Q 0.50 / 0.39 / 0.62. With #1961's quarter round, o and down [4096 → 4096] / [12288 → 4096] at
    /// 2,048 rows on 188 SMs (1.36 rounds of work) left the 128-row tile (3 whole rounds) and ran slower in the step: 86.8 → 91.6 and
    /// 235.5 → 241.1 µs per layer. <c>SHARPLIGHT_NATIVE_FP4_SK_COST</c> overrides it.
    /// </summary>
    private const double Fp4StreamKSplitRounds = 0.4;

    /// <summary>
    /// True when the dense FP4 GEMM launches of up to <paramref name="maxRows"/> rows carry the stream-K arguments (<c>F4_SKARGS</c>, #1961,
    /// docs/benchmarks/1961.md) and their persistent prompt tiles take the stream-K tail (<c>F4_SK</c> of gemm_fp4_native.cu,
    /// <see cref="Fp4StreamKTile"/>): the single and multi-output forms with tensor copies, and the dual form with the FP4 row store
    /// (<paramref name="quantizedStore"/>, <c>F4_QOUT</c>). The dual form's f32 / bf16 stores keep whole tiles: compiled with the schedule they
    /// ran 1-2 % slower at the row counts they do not split (RTX 5090). <c>SHARPLIGHT_NATIVE_FP4_SK=0</c> keeps whole tiles everywhere. The
    /// same results bit for bit.
    /// </summary>
    private bool UseFp4StreamK(bool dual, bool quantizedStore, long maxRows)
        => (!dual || quantizedStore) && DiagnosticSwitches.NativeFp4StreamK && NativeFp4TensorCopies(Math.Max(maxRows, 65));

    /// <summary>
    /// True when the FP4 GEMM tile of <paramref name="tileRows"/> token rows with tensor copies takes the stream-K tail in a launch with the
    /// stream-K arguments: the persistent prompt tiles (128 and 256 rows; the 64-row tile's grids stay within one round), of the dual form
    /// only the 256-row tile (its 128-row tile ran 1-2 % slower with the schedule).
    /// </summary>
    private static bool Fp4StreamKTile(int tileRows, bool dual) => dual ? tileRows == 256 : tileRows >= 128;

    /// <summary>
    /// The stream-K arguments of a dense FP4 GEMM launch (after its outputs, before the token count): the partials (one 256 x 128 f32 tile
    /// per persistent block, at most one block per SM: <see cref="LoweringOptions.ComputeUnits"/>) and one flag per computing warp and block.
    /// One pair serves every FP4 GEMM of the program; the launches writing them are ordered through them.
    /// </summary>
    private (KernelArg[] Args, TensorRef[] Writes) Fp4StreamKArgs()
    {
        long blocks = Math.Max(1L, _opt.ComputeUnits);
        long bytes = blocks * Fp4StreamKTileOutputs * 4;
        var scratch = _fp4StreamKScratch ??= NewBuffer(BufferKind.Activations, "fp4-streamk", 0);
        scratch.Bytes = Math.Max(scratch.Bytes, bytes);
        long flagBytes = blocks * Fp4StreamKWarps * 4;
        if (_fp4StreamKFlags is not { } flags || flags.Bytes < flagBytes)
        {
            flags = _fp4StreamKFlags = NewBuffer(BufferKind.Weight, "const:fp4-streamk-flags", flagBytes, init: new byte[flagBytes]);
        }

        var partials = new TensorRef(scratch, 0, DataType.F32, [bytes / 4], [1], null);
        var flagRef = new TensorRef(flags, 0, DataType.U32, [flagBytes / 4], [1], null);
        return ([Pointer(partials), Pointer(flagRef)], [partials, flagRef]);
    }

    /// <summary>
    /// The rounds of persistent-block work of <paramref name="tiles"/> tiles on <paramref name="blocks"/> blocks, as the FP4 GEMM's stream-K
    /// schedule runs them (<paramref name="streamK"/>): whole tiles take ceil(tiles / blocks) rounds; where the kernel splits the last tiles
    /// (at most <see cref="Fp4StreamKRounds"/> rounds and <see cref="Fp4StreamKIdle"/> % of the last round idle) tiles / blocks plus
    /// <see cref="Fp4StreamKSplitRounds"/> for the partials (RTX 5090, [4096 → 4096] at 2,048 rows: 256 tiles on 170 SMs, 64.5 → 58.9 µs, one
    /// round 32.3 µs).
    /// </summary>
    private static double Fp4Rounds(long tiles, long blocks, bool streamK)
    {
        long whole = tiles / blocks, rem = tiles % blocks;
        return streamK && Fp4StreamKSplits(tiles, blocks)
            ? (double)tiles / blocks + (DiagnosticSwitches.NativeFp4StreamKCost ?? Fp4StreamKSplitRounds)
            : whole + (rem != 0 ? 1 : 0);
    }

    /// <summary>
    /// True when the FP4 GEMM's stream-K schedule splits the last tiles of <paramref name="tiles"/> tiles on <paramref name="blocks"/>
    /// persistent blocks (the condition of <c>F4_SK</c> in gemm_fp4_native.cu): at least one and fewer than <see cref="Fp4StreamKRounds"/>
    /// whole rounds, and at least <see cref="Fp4StreamKIdle"/> % of the last round's blocks idle. Fewer tiles than blocks give a smaller grid
    /// of one round.
    /// </summary>
    private static bool Fp4StreamKSplits(long tiles, long blocks)
    {
        long whole = tiles / blocks, rem = tiles % blocks;
        return rem != 0 && whole >= 1 && whole < Fp4StreamKRounds && (blocks - rem) * 100 >= blocks * Fp4StreamKIdle;
    }
}
