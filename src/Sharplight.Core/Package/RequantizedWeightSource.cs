using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// A weight converted to another storage type row by row as it is read (<see cref="PackageQuantizer"/>): a read decodes and encodes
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

    public RequantizedWeightSource(WeightInfo weight, DataType to, IWeightRequantizer requantizer)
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
            var src = new byte[checked(rows * _srcRowBytes)];
            var dst = new byte[checked(rows * _dstRowBytes)];
            _source.Read(row * _srcRowBytes, src);
            _requantizer.Convert(_from, src, _to, dst, rows, _rowElements);
            long first = offset - row * _dstRowBytes;
            int n = (int)Math.Min(dst.LongLength - first, end - offset);
            dst.AsSpan((int)first, n).CopyTo(destination[(int)(offset - start)..]);
            offset += n;
            row += rows;
        }
    }

    public void Release() => _source.Release();
}
