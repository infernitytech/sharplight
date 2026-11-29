using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// A weight converted to another storage type row by row as it is read (<see cref="PackageQuantizer"/>): a read decodes and encodes
/// only the rows it covers, so writing a package streams through the tensor without holding it in memory. With an importance matrix,
/// rows are converted in runs that stay inside one matrix of a stacked weight (MoE experts), each with its own importance vector.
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
    private readonly long _rowsPerMatrix;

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
        _rowsPerMatrix = weight.Shape.Rank >= 2 ? weight.Shape[-2].Fixed : _rows;
        if (importance is not null)
        {
            long matrices = _rows / _rowsPerMatrix;
            if (importance.LongLength != matrices * _rowElements)
            {
                throw new ArgumentException(
                    $"Importance of {importance.LongLength} values for {weight.Name}: expected {matrices * _rowElements} ({matrices} x {_rowElements}).", nameof(importance));
            }

            _importance = importance;
        }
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
                long matrix = row / _rowsPerMatrix;
                rows = Math.Min(rows, (matrix + 1) * _rowsPerMatrix - row);
                importance = _importance.AsSpan(checked((int)(matrix * _rowElements)), checked((int)_rowElements));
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
