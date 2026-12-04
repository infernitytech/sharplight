using Sharplight.Package;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>
/// The CPU's <see cref="IWeightRequantizer"/>: decodes every weight format the CPU provider reads (the ggml block formats, FP8,
/// grouped and trellis formats, ...) and encodes f32 / f16 / bf16 and the formats of <c>Quant.Quantize</c> (ggml's reference
/// quantizers for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS and block-scaled FP8 E4M3, ggml's
/// importance-weighted quantizers of the same formats when an importance vector is given, and ggml's IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS /
/// IQ3_S / IQ1_S / IQ1_M quantizers, of which IQ2_XXS, IQ2_XS and IQ1_S need an importance vector), rows in parallel.
/// </summary>
public sealed unsafe class CpuWeightRequantizer : IWeightRequantizer
{
    private CpuWeightRequantizer()
    {
    }

    /// <summary>The instance.</summary>
    public static CpuWeightRequantizer Instance { get; } = new();

    /// <inheritdoc/>
    public bool CanDecode(DataType type) => Quant.FormatOf(type) is not null;

    /// <inheritdoc/>
    public bool CanEncode(DataType type)
        => type == DataType.F32 || type == DataType.F16 || type == DataType.BF16 || (Quant.FormatOf(type) is { } f && Quant.CanQuantizeRow(f));

    /// <inheritdoc/>
    public bool UsesImportance(DataType type) => Quant.FormatOf(type) is { } f && Quant.UsesImportance(f);

    /// <inheritdoc/>
    public bool RequiresImportance(DataType type) => Quant.FormatOf(type) is { } f && Quant.RequiresImportance(f);

    /// <inheritdoc/>
    public void Convert(DataType from, ReadOnlySpan<byte> source, DataType to, Span<byte> destination, long rows, long rowElements)
        => Convert(from, source, to, destination, rows, rowElements, default);

    /// <inheritdoc/>
    public void Convert(DataType from, ReadOnlySpan<byte> source, DataType to, Span<byte> destination, long rows, long rowElements, ReadOnlySpan<float> importance)
    {
        if (!importance.IsEmpty && importance.Length != rowElements)
        {
            throw new ArgumentException($"{importance.Length} importance values for rows of {rowElements}.", nameof(importance));
        }

        bool weighted = !importance.IsEmpty && UsesImportance(to);
        var src = Quant.FormatOf(from) ?? throw new NotSupportedException($"Decoding {from.Name}");
        if (!CanEncode(to))
        {
            throw new NotSupportedException($"Encoding {to.Name}");
        }

        if (!weighted && RequiresImportance(to))
        {
            throw new ArgumentException($"Encoding {to.Name} needs an importance vector.", nameof(importance));
        }

        long srcRow = from.ByteSize(rowElements);
        long dstRow = to.ByteSize(rowElements);
        if (source.Length < rows * srcRow || destination.Length < rows * dstRow)
        {
            throw new ArgumentException($"Buffers too small for {rows} rows of {rowElements} elements.");
        }

        fixed (byte* ps = source)
        fixed (byte* pd = destination)
        fixed (float* pi = importance)
        {
            nint s = (nint)ps;
            nint d = (nint)pd;
            nint w = weighted ? (nint)pi : 0;
            long perTask = Math.Max(1, (1L << 16) / Math.Max(1, rowElements));
            long tasks = (rows + perTask - 1) / perTask;
            Parallel.For(0, tasks, t =>
            {
                var buffer = new float[rowElements];
                fixed (float* f = buffer)
                {
                    for (long r = t * perTask, end = Math.Min(rows, r + perTask); r < end; r++)
                    {
                        Quant.Dequantize(src, (byte*)s + r * srcRow, rowElements, f);
                        Encode(to, f, rowElements, (byte*)d + r * dstRow, (float*)w);
                    }
                }
            });
        }
    }

    private static void Encode(DataType to, float* x, long count, byte* dst, float* importance)
    {
        if (to == DataType.F32)
        {
            Buffer.MemoryCopy(x, dst, count * 4, count * 4);
        }
        else if (to == DataType.F16)
        {
            var h = (ushort*)dst;
            for (long i = 0; i < count; i++)
            {
                h[i] = Simd.FloatToHalf(x[i]);
            }
        }
        else if (to == DataType.BF16)
        {
            var h = (ushort*)dst;
            for (long i = 0; i < count; i++)
            {
                h[i] = BFloat16.FromFloat(x[i]);
            }
        }
        else
        {
            Quant.QuantizeRow(Quant.FormatOf(to)!.Value, x, count, dst, importance);
        }
    }
}
