using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Block-split (or block-scaled) rows the Slang int8 GEMM's store epilogue writes for an f32-weights split-f16 GEMM reading the group's
    /// output (<c>Y_SPLIT</c> in mmq.slang, #1747; see <see cref="PlanMmqSplitStore"/>): the rows, the step row counts whose unsplit launch
    /// writes them, the step from which it skips the f32 rows (once lowering is done) and the kernel of a tile height and store mode
    /// (0: f32 rows only, 1: f32 and split rows, 2: split rows only; every mode takes the rows' pointer, <c>MQ_YS</c>).
    /// </summary>
    private sealed record MmqSplitStore(TensorRef Copy, Func<long, bool> Stores, Func<long> SkipFrom, Func<int, int, CompiledKernel> Kernel);

    /// <summary>
    /// Plans the split rows of the group output <paramref name="value"/> that the store epilogue <paramref name="store"/> of int8 GEMM
    /// <paramref name="p"/> (integer form <paramref name="integer"/>) writes: before, the store wrote f32 rows only and the f32-weights
    /// split-f16 GEMM reading them (the MLP down projection that static int8 QDQ files leave unquantized) converted them in a <c>split_rows</c>
    /// launch of its own, reading 4 bytes per value back (ViT-B/16 GELU output, 19 MB per layer at 1,576 rows). With
    /// <see cref="DeviceFeatures.MatrixMmaLayout"/> (each quad of lanes holds whole 32-column block rows of a fragment pair), 32-lane
    /// subgroups, even fragment columns in both tile layouts, N a multiple of 32, an 8-byte aligned output and a split-f16 reader
    /// (<see cref="ProducerSplitCode"/>), the rows are registered in <see cref="_splitCopies"/> as block-scaled rows
    /// (<see cref="ActivationCode.ScaledF16Blocks"/>, fast precision's single products) or block-split rows
    /// (<see cref="ActivationCode.SplitF16Blocks"/>; not for a store of column members, #1746), which the reader takes with <c>X_BLOCKS</c> (<see cref="ReadsBlockSplit"/>). They are
    /// written at the steps whose unsplit launch applies the store (<paramref name="storeRows"/>) and the reader runs its GEMM (more than
    /// <see cref="MatvecMaxRows"/> rows); other steps convert into the same rows. Once every reader takes them
    /// (<see cref="ReadersUseCopyFrom"/>) the store skips the f32 rows. <c>SHARPLIGHT_MMQ_SPLIT_STORE=0</c> disables it.
    /// </summary>
    private MmqSplitStore? PlanMmqSplitStore(MatMulPlan p, MmqEpilogueCode store, Value value, bool integer, Func<long, bool> storeRows, long rowsMax,
        Func<int, Dictionary<string, string>> macros)
    {
        var y = store.Output;
        if (store.Members is not null || !DiagnosticSwitches.MmqSplitStore || !DiagnosticSwitches.MmqStorePairs || !_opt.Has(DeviceFeatures.MatrixMmaLayout)
            || _compiler.CompilesCuda(_opt.Target) || _launchCondition is not null || _opt.MatMulInputStatistics is not null || _opt.SubgroupSize != 32
            || DiagnosticSwitches.MmqGenericLayout || MmqLayout(64, integer)[3] % 2 != 0 || MmqLayout(128, integer)[3] % 2 != 0
            || p.N % 32 != 0 || y.ByteOffset % 8 != 0 || ProducerSplitCode(value, y) is not { } readerCode)
        {
            return null;
        }

        Func<long, bool> written = rows => rows > MatvecMaxRows && storeRows(rows);
        long first = MatvecMaxRows + 1;
        while (first <= rowsMax && !written(first))
        {
            first++;
        }

        if (first > rowsMax)
        {
            return null;
        }

        var code = BlockCodeOf(readerCode == ActivationCode.ScaledF16);
        var copy = AddSplitCopy(value, y, code, written);

        // Decided after lowering: whether a reader takes the rows at all (else the store writes f32 rows only), and from which step every
        // reader does (the f32 rows are then skipped).
        bool used = false;
        long skipFrom = long.MaxValue;
        _deferredCopyChecks.Add(() =>
        {
            used = _copyReaders.ContainsKey(value);
            skipFrom = ReadersUseCopyFrom(value, first, rowsMax);
        });

        CompiledKernel Kernel(int tileRows, int mode)
        {
            var m = new Dictionary<string, string>(macros(tileRows)) { ["MQ_YS"] = "1" };
            if (mode > 0)
            {
                m["Y_SPLIT"] = mode.ToString(CultureInfo.InvariantCulture);
                if (code == ActivationCode.ScaledF16Blocks)
                {
                    m["Y_SPLIT_PARTS"] = "1";
                }
            }

            return MmqEpilogueKernel(store, m);
        }

        return new MmqSplitStore(copy, rows => used && written(rows), () => skipFrom, Kernel);
    }
}
