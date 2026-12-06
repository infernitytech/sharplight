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
    /// (at most <see cref="Fp4StreamKRounds"/> rounds and <see cref="Fp4StreamKIdle"/> % of the last round idle) tiles / blocks plus a quarter
    /// round for the partials (RTX 5090, [4096 → 4096] at 2,048 rows: 256 tiles on 170 SMs, 64.5 → 58.9 µs, one round 35.7 µs).
    /// </summary>
    private static double Fp4Rounds(long tiles, long blocks, bool streamK)
    {
        long whole = tiles / blocks, rem = tiles % blocks;
        bool split = streamK && rem != 0 && whole >= 1 && whole < Fp4StreamKRounds && (blocks - rem) * 100 >= blocks * Fp4StreamKIdle;
        return split ? (double)tiles / blocks + 0.25 : whole + (rem != 0 ? 1 : 0);
    }
}
