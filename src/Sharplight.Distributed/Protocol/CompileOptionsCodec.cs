using Sharplight.Runtime;

namespace Sharplight.Distributed.Protocol;

/// <summary>The device-independent compile options a coordinator sends with a segment (bounds, precision, feature switches).</summary>
internal static class CompileOptionsCodec
{
    public static void Write(PayloadWriter w, CompileOptions options)
    {
        w.Int64(options.MaxTokens).Int64(options.ContextLength).Map(options.SymbolBounds).Strings([.. options.DisabledFeatures]);
        w.Bool(options.SplitHalfMatMul).Int32((int)options.MatrixPrecision).Int64(options.RowInvariantRows);
        w.Int32((int)options.ActivationPrecision).Int32(Tristate(options.ExactSingleRowActivations));
        var kernels = options.MatMulKernels;
        w.Bool(kernels is not null);
        if (kernels is not null)
        {
            WriteFormats(w, kernels.Int8GemmFormats);
            WriteFormats(w, kernels.Int8GemmLargeOnlyFormats);
            w.Int32(Tristate(kernels.PreferWorkgroupMatrixGemm));
        }

        w.Bool(options.BatchInvariant);
        var performance = options.Performance;
        w.Int32(Tristate(performance.Bf16ResidualStream)).Int32(Tristate(performance.Bf16GatedActivations));
        w.Int32(Tristate(performance.Bf16ProjectionOutputs)).Int32(Tristate(performance.FusedAttentionGate));
    }

    /// <summary>The options as sent; the worker adds its own weight sharing, expert store and cancellation.</summary>
    public static CompileOptions Read(PayloadReader r, SharedWeights? sharedWeights, Runtime.Experts.ExpertStore? diskExperts, CancellationToken cancellationToken)
    {
        long maxTokens = r.Int64();
        long context = r.Int64();
        var bounds = new Dictionary<string, long>(StringComparer.Ordinal);
        r.Map(bounds);
        var disabled = r.Strings().ToHashSet(StringComparer.Ordinal);
        bool splitHalf = r.Bool();
        var matrixPrecision = (MatrixPrecision)r.Int32();
        long rowInvariant = r.Int64();
        var activationPrecision = (ActivationPrecision)r.Int32();
        bool? exactSingleRow = Tristate(r.Int32());
        var kernels = r.Bool()
            ? new MatMulKernelOptions
            {
                Int8GemmFormats = ReadFormats(r),
                Int8GemmLargeOnlyFormats = ReadFormats(r),
                PreferWorkgroupMatrixGemm = Tristate(r.Int32()),
            }
            : null;
        bool batchInvariant = r.Bool();
        var performance = new PerformanceOptions
        {
            Bf16ResidualStream = Tristate(r.Int32()),
            Bf16GatedActivations = Tristate(r.Int32()),
            Bf16ProjectionOutputs = Tristate(r.Int32()),
            FusedAttentionGate = Tristate(r.Int32()),
        };
        return new CompileOptions
        {
            MaxTokens = maxTokens,
            ContextLength = context,
            SymbolBounds = bounds,
            DisabledFeatures = disabled,
            SplitHalfMatMul = splitHalf,
            MatrixPrecision = matrixPrecision,
            RowInvariantRows = rowInvariant,
            ActivationPrecision = activationPrecision,
            ExactSingleRowActivations = exactSingleRow,
            MatMulKernels = kernels,
            BatchInvariant = batchInvariant,
            Performance = performance == PerformanceOptions.Default ? PerformanceOptions.Default : performance,
            SharedWeights = sharedWeights,
            DiskExperts = diskExperts,
            CancellationToken = cancellationToken,
        };
    }

    private static int Tristate(bool? value) => value switch { null => -1, false => 0, true => 1 };

    private static bool? Tristate(int value) => value switch { -1 => null, 0 => false, _ => true };

    /// <summary>A format set as a presence flag plus the format names.</summary>
    private static void WriteFormats(PayloadWriter w, IReadOnlySet<Tensors.DataType>? formats)
    {
        w.Bool(formats is not null);
        if (formats is not null)
        {
            w.Strings([.. formats.Select(format => format.Name)]);
        }
    }

    private static HashSet<Tensors.DataType>? ReadFormats(PayloadReader r)
        => r.Bool() ? [.. r.Strings().Select(Tensors.DataType.Get)] : null;
}
