using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// A weight converted to another storage type row by row as it is read (<see cref="PackageTools.Quantize"/>): a read decodes and encodes
/// only the rows it covers, so writing a package streams through the tensor without holding it in memory.
/// </summary>
internal sealed class RequantizedWeightSource : IWeightSource
{
    private const long ChunkBytes = 16L << 20;
    private readonly IWeightSource _source;
    private readonly DataType _from;
    private readonly DataType _to;
    private readonly IWeightRequantizer _requantizer;
    private readonly long _rows;
    private readonly long _rowElements;
    private readonly long _srcRowBytes;
    private readonly long _dstRowBytes;
    private readonly float[]? _importance;
    private readonly long _rowsPerSlice;

    /// <param name="weight">The weight to convert.</param>
    /// <param name="to">The target type.</param>
    /// <param name="requantizer">Converts the rows.</param>
    /// <param name="importance">
    /// Importance weights: <c>S · K</c> values for <c>S</c> equal slices of the rows (experts of a stacked weight; 1 otherwise), or
    /// <see langword="null"/>.
    /// </param>
    public RequantizedWeightSource(WeightInfo weight, DataType to, IWeightRequantizer requantizer, float[]? importance = null)
    {
        _source = weight.Source;
        _from = weight.Type;
        _to = to;
        _requantizer = requantizer;
        _rowElements = weight.Shape[-1].Fixed;
        _rows = weight.Shape.Elements() / _rowElements;
        _srcRowBytes = _from.ByteSize(_rowElements);
        _dstRowBytes = _to.ByteSize(_rowElements);
        ByteLength = _rows * _dstRowBytes;
        _importance = importance;
        long slices = importance is null ? 1 : importance.LongLength / _rowElements;
        if (importance is not null && (slices < 1 || slices * _rowElements != importance.LongLength || _rows % slices != 0))
        {
            throw new ArgumentException($"{importance.LongLength} importance values do not fit {weight.Name} ({_rows} rows of {_rowElements}).", nameof(importance));
        }

        _rowsPerSlice = _rows / slices;
    }

    public long ByteLength { get; }

    public void Read(long offset, Span<byte> destination)
    {
        if (offset < 0 || offset + destination.Length > ByteLength)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"[{offset}, {offset + destination.Length}) outside [0, {ByteLength}).");
        }

        long rowsPerChunk = Math.Max(1, ChunkBytes / Math.Max(_srcRowBytes, _dstRowBytes));
        long start = offset;
        long end = offset + destination.Length;
        long row = offset / _dstRowBytes;
        while (offset < end)
        {
            long rows = Math.Min(rowsPerChunk, _rows - row);
            ReadOnlySpan<float> importance = default;
            if (_importance is not null)
            {
                // A chunk never crosses a slice (expert) boundary: each slice has its own vector.
                long slice = row / _rowsPerSlice;
                rows = Math.Min(rows, (slice + 1) * _rowsPerSlice - row);
                importance = _importance.AsSpan((int)(slice * _rowElements), (int)_rowElements);
            }

            var src = new byte[checked(rows * _srcRowBytes)];
            var dst = new byte[checked(rows * _dstRowBytes)];
            _source.Read(row * _srcRowBytes, src);
            _requantizer.Convert(_from, src, _to, dst, rows, _rowElements, importance);
            long first = offset - row * _dstRowBytes;
            int n = (int)Math.Min(dst.LongLength - first, end - offset);
            dst.AsSpan((int)first, n).CopyTo(destination[(int)(offset - start)..]);
            offset += n;
            row += rows;
        }
    }

    public void Release() => _source.Release();
}
