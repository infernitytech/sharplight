using System.Buffers;
using System.Buffers.Binary;
using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// The dense bytes of a <see cref="CodebookWeight"/>, decoded row by row as they are read: every element is the sum of the selected codebook
/// vectors, rounded to the codebook type, times the output group's scale (rounded to the codebook type), rounded again. This equals the
/// reference <c>aqlm</c> implementation (<c>_dequantize_weight</c>) bit for bit. Decoded rows are not cached; tensors that are not
/// directly addressable are read into memory on first use and kept until <see cref="Release"/>. Thread-safe.
/// </summary>
internal sealed unsafe class CodebookWeightSource : IWeightSource
{
    private readonly Tensor _codes;
    private readonly Tensor _codebooks;
    private readonly Tensor _scales;
    private readonly DataType _type;
    private readonly int _inGroups;
    private readonly int _codebookCount;
    private readonly long _codebookSize;
    private readonly long _outGroupSize;
    private readonly int _inGroupSize;
    private readonly long _rows;
    private readonly int _rowBytes;

    /// <param name="weight">The codebook form; its layout must be valid (<see cref="CodebookWeight.ToDense"/> checks it).</param>
    public CodebookWeightSource(CodebookWeight weight)
    {
        Weight = weight;
        _codes = new Tensor(weight.Codes);
        _codebooks = new Tensor(weight.Codebooks);
        _scales = new Tensor(weight.Scales);
        _type = weight.Codebooks.Type;
        _inGroups = checked((int)weight.Codes.Shape[1].Fixed);
        _codebookCount = checked((int)weight.Codebooks.Shape[0].Fixed);
        _codebookSize = weight.Codebooks.Shape[1].Fixed;
        _outGroupSize = weight.Codebooks.Shape[2].Fixed;
        _inGroupSize = checked((int)weight.Codebooks.Shape[3].Fixed);
        _rows = weight.Codes.Shape[0].Fixed * _outGroupSize;
        _rowBytes = checked((int)_type.ByteSize((long)_inGroups * _inGroupSize));
    }

    /// <summary>The form the bytes are decoded from.</summary>
    public CodebookWeight Weight { get; }

    /// <inheritdoc/>
    public long ByteLength => _rows * _rowBytes;

    /// <inheritdoc/>
    public void Read(long offset, Span<byte> destination)
    {
        if (offset < 0 || offset + destination.Length > ByteLength)
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        byte[]? partial = null;
        float[] sums = ArrayPool<float>.Shared.Rent(_inGroupSize);
        try
        {
            while (!destination.IsEmpty)
            {
                long row = offset / _rowBytes;
                int inRow = (int)(offset - row * _rowBytes);
                int take = Math.Min(_rowBytes - inRow, destination.Length);
                if (take == _rowBytes)
                {
                    DecodeRow(row, destination[..take], sums.AsSpan(0, _inGroupSize));
                }
                else
                {
                    partial ??= ArrayPool<byte>.Shared.Rent(_rowBytes);
                    DecodeRow(row, partial.AsSpan(0, _rowBytes), sums.AsSpan(0, _inGroupSize));
                    partial.AsSpan(inRow, take).CopyTo(destination);
                }

                offset += take;
                destination = destination[take..];
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(sums);
            if (partial is not null)
            {
                ArrayPool<byte>.Shared.Return(partial);
            }
        }
    }

    /// <inheritdoc/>
    public void Release()
    {
        _codes.Release();
        _codebooks.Release();
        _scales.Release();
    }

    /// <summary>Writes dense row <paramref name="row"/> (the reference sums in the codebook type, then scales).</summary>
    private void DecodeRow(long row, Span<byte> destination, Span<float> sums)
    {
        long outGroup = row / _outGroupSize;
        long within = row % _outGroupSize;
        int codeBytes = _codes.Type.ElementSize;
        var codes = _codes.Elements(outGroup * _inGroups * _codebookCount, (long)_inGroups * _codebookCount);
        float scale = Round(Load(_scales.Elements(outGroup, 1), 0, _scales.Type));
        long mask = _codebookSize - 1;
        for (int inGroup = 0; inGroup < _inGroups; inGroup++)
        {
            sums.Clear();
            for (int c = 0; c < _codebookCount; c++)
            {
                long code = ReadCode(codes[((inGroup * _codebookCount + c) * codeBytes)..]) & mask;
                var vector = _codebooks.Elements(((c * _codebookSize + code) * _outGroupSize + within) * _inGroupSize, _inGroupSize);
                for (int i = 0; i < sums.Length; i++)
                {
                    sums[i] += Load(vector, i, _type);
                }
            }

            for (int i = 0; i < sums.Length; i++)
            {
                Store(destination[((inGroup * _inGroupSize + i) * 2)..], Round(sums[i]) * scale);
            }
        }
    }

    private long ReadCode(ReadOnlySpan<byte> bytes)
        => _codes.Type == DataType.I16 ? BinaryPrimitives.ReadInt16LittleEndian(bytes)
            : _codes.Type == DataType.I8 ? (sbyte)bytes[0]
            : _codes.Type == DataType.U8 ? bytes[0]
            : BinaryPrimitives.ReadInt32LittleEndian(bytes);

    private static float Load(ReadOnlySpan<byte> bytes, int index, DataType type)
        => type == DataType.F16 ? (float)BinaryPrimitives.ReadHalfLittleEndian(bytes[(index * 2)..])
            : type == DataType.BF16 ? BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(index * 2)..]) << 16)
            : BinaryPrimitives.ReadSingleLittleEndian(bytes[(index * 4)..]);

    /// <summary>Rounds to the codebook type, as every tensor operation of the reference does.</summary>
    private float Round(float value)
    {
        if (_type == DataType.F16)
        {
            return (float)(Half)value;
        }

        if (float.IsNaN(value))
        {
            return value;
        }

        uint bits = BitConverter.SingleToUInt32Bits(value);
        return BitConverter.UInt32BitsToSingle((bits + 0x7FFFu + ((bits >> 16) & 1)) & 0xFFFF0000u);
    }

    private void Store(Span<byte> destination, float value)
    {
        if (_type == DataType.F16)
        {
            BinaryPrimitives.WriteHalfLittleEndian(destination, (Half)value);
            return;
        }

        BinaryPrimitives.WriteUInt16LittleEndian(destination, (ushort)(BitConverter.SingleToUInt32Bits(Round(value)) >> 16));
    }

    /// <summary>One of the three tensors: read in place when it is addressable, else through a copy in memory.</summary>
    private sealed class Tensor(WeightInfo weight)
    {
        private byte[]? _copy;

        public DataType Type => weight.Type;

        public ReadOnlySpan<byte> Elements(long first, long count)
        {
            int size = weight.Type.ElementSize;
            if (first < 0 || (first + count) * size > weight.ByteSize)
            {
                throw new ArgumentOutOfRangeException(nameof(first));
            }

            nint pointer = weight.Source.TryGetPointer();
            int bytes = checked((int)(count * size));
            return pointer != 0 ? new ReadOnlySpan<byte>((byte*)pointer + first * size, bytes) : Copy().AsSpan(checked((int)(first * size)), bytes);
        }

        public void Release() => Volatile.Write(ref _copy, null);

        private byte[] Copy()
        {
            var copy = Volatile.Read(ref _copy);
            if (copy is null)
            {
                copy = weight.ReadArray();
                Volatile.Write(ref _copy, copy);
            }

            return copy;
        }
    }
}
