using System.Buffers;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A <see cref="DataType.Q4Z_G32"/> / <see cref="DataType.Q8Z_G32"/> weight whose zero points are all the midpoint code
/// (<c>WeightInfo.SymmetricZero</c>) read as <see cref="DataType.Q4_0"/> / <see cref="DataType.Q8_0"/> blocks: the same values,
/// 18 instead of 20 (34 instead of 36) bytes per 32 (#1314). Q4_0 keeps the codes as they are (value d * (q - 8)); Q8_0 stores
/// them signed (q - 128). Converted while read, in chunks; nothing is cached.
/// </summary>
internal sealed class SymmetricBlockSource : IWeightSource
{
    private const int ChunkBlocks = 1 << 14;

    private readonly IWeightSource _source;
    private readonly bool _eightBit;
    private readonly int _fromBytes;
    private readonly int _toBytes;
    private readonly long _blocks;

    /// <summary>Reads <paramref name="source"/> (blocks of <paramref name="from"/>) as blocks of <see cref="Target"/>(<paramref name="from"/>).</summary>
    /// <exception cref="ArgumentException"><paramref name="from"/> is not Q4Z_G32 or Q8Z_G32.</exception>
    public SymmetricBlockSource(IWeightSource source, DataType from)
    {
        var to = Target(from) ?? throw new ArgumentException($"{from} has no symmetric block form.", nameof(from));
        _source = source;
        _eightBit = from == DataType.Q8Z_G32;
        _fromBytes = from.BlockBytes;
        _toBytes = to.BlockBytes;
        _blocks = source.ByteLength / _fromBytes;
    }

    /// <summary>The block type a symmetric <paramref name="from"/> weight is read as, or null when it has none.</summary>
    public static DataType? Target(DataType from)
        => from == DataType.Q4Z_G32 ? DataType.Q4_0 : from == DataType.Q8Z_G32 ? DataType.Q8_0 : null;

    /// <inheritdoc/>
    public long ByteLength => _blocks * _toBytes;

    /// <inheritdoc/>
    public void Materialize() => _source.Materialize();

    /// <inheritdoc/>
    public void Release() => _source.Release();

    /// <inheritdoc/>
    public void Read(long offset, Span<byte> destination)
    {
        if (offset < 0 || offset + destination.Length > ByteLength)
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        long first = offset / _toBytes;
        long end = (offset + destination.Length + _toBytes - 1) / _toBytes;
        byte[] from = ArrayPool<byte>.Shared.Rent(ChunkBlocks * _fromBytes);
        byte[] to = ArrayPool<byte>.Shared.Rent(ChunkBlocks * _toBytes);
        try
        {
            for (long b = first; b < end; b += ChunkBlocks)
            {
                int n = (int)Math.Min(ChunkBlocks, end - b);
                _source.Read(b * _fromBytes, from.AsSpan(0, n * _fromBytes));
                Convert(from.AsSpan(0, n * _fromBytes), to.AsSpan(0, n * _toBytes), n);
                // the part of these blocks' bytes that falls into [offset, offset + destination.Length)
                long start = Math.Max(b * _toBytes, offset);
                long stop = Math.Min((b + n) * _toBytes, offset + destination.Length);
                to.AsSpan((int)(start - b * _toBytes), (int)(stop - start)).CopyTo(destination[(int)(start - offset)..]);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(from);
            ArrayPool<byte>.Shared.Return(to);
        }
    }

    /// <summary>{ f16 d; f16 z; codes } → { f16 d; codes }, the 8-bit codes made signed.</summary>
    private void Convert(ReadOnlySpan<byte> from, Span<byte> to, int blocks)
    {
        int codes = _toBytes - 2;
        for (int i = 0; i < blocks; i++)
        {
            var src = from.Slice(i * _fromBytes, _fromBytes);
            var dst = to.Slice(i * _toBytes, _toBytes);
            src[..2].CopyTo(dst);
            src.Slice(4, codes).CopyTo(dst[2..]);
            if (_eightBit)
            {
                for (int j = 2; j < _toBytes; j++)
                {
                    dst[j] ^= 0x80;
                }
            }
        }
    }
}
