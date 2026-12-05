using System.Runtime.InteropServices;

namespace Sharplight.Models;

/// <summary>
/// An f32 weight [rows, rowLength] whose element [r, i] is <c>(float)(code[r, i] · (double)scale[r])</c>: int8 codes times one f32 scale per row,
/// the value of a per-row dequantization of int8 weights (#1743). Reads produce the f32 values lazily (cached until <see cref="Release"/>, like
/// <see cref="DerivedWeightSource"/>); consumers that want the integers (the int8 products of <c>QuantizedProducts</c>) take them from
/// <see cref="ReadCodes"/> and <see cref="Scales"/> instead of recovering them from the values.
/// </summary>
internal sealed class ScaledCodesWeightSource : IWeightSource
{
    private readonly Func<sbyte[]> _codes;
    private Lazy<byte[]> _data;

    /// <summary>Creates the source.</summary>
    /// <param name="rows">Rows of the weight.</param>
    /// <param name="rowLength">Elements per row.</param>
    /// <param name="codes">Reads the codes [rows · rowLength], row-major (the array may be shared: readers do not change it).</param>
    /// <param name="scales">The scale of each row.</param>
    public ScaledCodesWeightSource(long rows, long rowLength, Func<sbyte[]> codes, float[] scales)
    {
        if (scales.LongLength != rows)
        {
            throw new ArgumentException($"{scales.Length} scales for {rows} rows.", nameof(scales));
        }

        Rows = rows;
        RowLength = rowLength;
        Scales = scales;
        _codes = codes;
        _data = Create();
    }

    /// <summary>Rows of the weight.</summary>
    public long Rows { get; }

    /// <summary>Elements per row.</summary>
    public long RowLength { get; }

    /// <summary>The scale of each row (do not change).</summary>
    public float[] Scales { get; }

    public long ByteLength => Rows * RowLength * sizeof(float);

    /// <summary>The codes [rows · rowLength], row-major (may be shared: do not change them).</summary>
    /// <exception cref="InvalidDataException">The reader returned another number of codes.</exception>
    public sbyte[] ReadCodes()
    {
        var codes = _codes();
        if (codes.LongLength != Rows * RowLength)
        {
            throw new InvalidDataException($"Scaled codes: {codes.LongLength} codes, expected {Rows * RowLength}.");
        }

        return codes;
    }

    /// <summary>
    /// The rows of several sources one after the other (a merged projection), with the codes of every part, or <see langword="null"/> when
    /// the parts differ in row length.
    /// </summary>
    public static ScaledCodesWeightSource? ConcatRows(IReadOnlyList<ScaledCodesWeightSource> parts)
    {
        long rowLength = parts[0].RowLength;
        if (parts.Any(p => p.RowLength != rowLength))
        {
            return null;
        }

        var scales = parts.SelectMany(p => p.Scales).ToArray();
        return new ScaledCodesWeightSource(scales.LongLength, rowLength, () =>
        {
            var codes = new sbyte[scales.LongLength * rowLength];
            long at = 0;
            foreach (var p in parts)
            {
                var c = p.ReadCodes();
                c.AsSpan().CopyTo(codes.AsSpan(checked((int)at)));
                at += c.LongLength;
            }

            return codes;
        }, scales);
    }

    public void Materialize() => _ = _data.Value;

    public void Read(long offset, Span<byte> destination) => _data.Value.AsSpan(checked((int)offset), destination.Length).CopyTo(destination);

    public void Release()
    {
        if (_data.IsValueCreated)
        {
            Interlocked.Exchange(ref _data, Create());
        }
    }

    private Lazy<byte[]> Create() => new(() =>
    {
        var codes = ReadCodes();
        var bytes = GC.AllocateUninitializedArray<byte>(checked((int)ByteLength));
        long k = RowLength;
        Parallel.For(0L, Rows, r =>
        {
            double s = Scales[r];
            var row = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(checked((int)(r * k * sizeof(float))), checked((int)(k * sizeof(float)))));
            var rowCodes = codes.AsSpan(checked((int)(r * k)), (int)k);
            for (int i = 0; i < row.Length; i++)
            {
                row[i] = (float)(rowCodes[i] * s);
            }
        });
        return bytes;
    });
}
