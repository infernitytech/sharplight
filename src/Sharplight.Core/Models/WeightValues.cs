using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// Host-side reads of weights as f32 values and the lazily converted f32 weights built from them: the one place for the
/// "decode a stored tensor to floats" step that adapters and every importer use when they fold, widen or reorder weights (#1528).
/// </summary>
internal static class WeightValues
{
    /// <summary>True for the float types the ranged <see cref="ReadFloats(WeightInfo, long, long)"/> reads (f32, f16, bf16).</summary>
    /// <param name="type">A storage type.</param>
    public static bool IsFloat(DataType type) => type == DataType.F32 || type == DataType.F16 || type == DataType.BF16;

    /// <summary>
    /// The values of a weight as f32: f32, f16, bf16, f64, the integer types, the FP8 types and every block type
    /// <see cref="BlockDecoder"/> decodes. Optionally maps each element.
    /// </summary>
    /// <param name="weight">The weight.</param>
    /// <param name="map">An element-wise function applied after decoding, or <see langword="null"/>.</param>
    /// <exception cref="NotSupportedException">The weight's type has no host decoder.</exception>
    public static float[] ReadFloats(WeightInfo weight, Func<float, float>? map = null)
    {
        ArgumentNullException.ThrowIfNull(weight);
        float[] values;
        using (var pooled = weight.ReadPooled())
        {
            values = Decode(weight.Name, weight.Type, pooled.Span, weight.Shape.Elements());
        }

        if (map != null)
        {
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = map(values[i]);
            }
        }

        return values;
    }

    /// <summary><paramref name="count"/> values of an f32, f16 or bf16 weight starting at element <paramref name="first"/> (a row of a table), read without loading the rest.</summary>
    /// <param name="weight">The weight.</param>
    /// <param name="first">The first element.</param>
    /// <param name="count">The number of elements.</param>
    /// <exception cref="NotSupportedException">The weight has another type.</exception>
    public static float[] ReadFloats(WeightInfo weight, long first, long count)
    {
        ArgumentNullException.ThrowIfNull(weight);
        var values = new float[count];
        if (weight.Type == DataType.F32)
        {
            weight.Source.Read(first * sizeof(float), MemoryMarshal.AsBytes(values.AsSpan()));
            return values;
        }

        if (!IsFloat(weight.Type))
        {
            throw new NotSupportedException($"{weight.Name}: {weight.Type} cannot be read as floats.");
        }

        var raw = new ushort[count];
        weight.Source.Read(first * sizeof(ushort), MemoryMarshal.AsBytes(raw.AsSpan()));
        bool f16 = weight.Type == DataType.F16;
        for (int i = 0; i < raw.Length; i++)
        {
            values[i] = f16 ? (float)BitConverter.UInt16BitsToHalf(raw[i]) : BitConverter.Int32BitsToSingle(raw[i] << 16);
        }

        return values;
    }

    /// <summary>The values of the raw bytes of a tensor of <paramref name="type"/> as f32 (the types <see cref="ReadFloats(WeightInfo, Func{float, float}?)"/> reads).</summary>
    /// <param name="type">The storage type.</param>
    /// <param name="bytes">The tensor bytes.</param>
    /// <param name="name">The tensor name, for the error message.</param>
    /// <exception cref="NotSupportedException"><paramref name="type"/> has no host decoder.</exception>
    public static float[] Decode(DataType type, ReadOnlySpan<byte> bytes, string? name = null)
        => Decode(name ?? "tensor", type, bytes, type.BlockSize == 1 ? bytes.Length / type.BlockBytes : bytes.Length / type.BlockBytes * (long)type.BlockSize);

    /// <summary>The values of an f32 weight source (raw little-endian floats, e.g. a model attachment) as an array.</summary>
    /// <param name="source">The source; its byte length is a multiple of 4.</param>
    public static float[] ReadF32(IWeightSource source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var values = new float[source.ByteLength / sizeof(float)];
        source.Read(0, MemoryMarshal.AsBytes(values.AsSpan()));
        return values;
    }

    /// <summary>The little-endian bytes of <paramref name="values"/> (an f32 weight's storage).</summary>
    /// <param name="values">The values.</param>
    public static byte[] ToBytes(ReadOnlySpan<float> values) => MemoryMarshal.AsBytes(values).ToArray();

    /// <summary>
    /// The weight converted to f32 on first read (any type <see cref="ReadFloats(WeightInfo, Func{float, float}?)"/> decodes), optionally
    /// under another shape with the same element count and with an element-wise function applied.
    /// </summary>
    /// <param name="weight">The weight.</param>
    /// <param name="name">The name of the converted weight.</param>
    /// <param name="shape">The shape to give it, or <see langword="null"/> for the weight's own.</param>
    /// <param name="map">An element-wise function, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentException"><paramref name="shape"/> has a different element count.</exception>
    public static WeightInfo ToF32(WeightInfo weight, string name, Shape? shape = null, Func<float, float>? map = null)
    {
        ArgumentNullException.ThrowIfNull(weight);
        var s = shape ?? weight.Shape;
        if (s.Elements() != weight.Shape.Elements())
        {
            throw new ArgumentException($"{weight.Name}: cannot view {weight.Shape} as {s}.");
        }

        return WeightInfo.Derived(name, DataType.F32, s, () => ToBytes(ReadFloats(weight, map)));
    }

    /// <summary>
    /// Decodes the first <c>destination.Length</c> elements of the raw bytes of a tensor of <paramref name="type"/> into <paramref name="destination"/>
    /// (the types <see cref="ReadFloats(WeightInfo, Func{float, float}?)"/> reads; for block types a whole number of blocks). The one span decoder for
    /// rows, ranges and scalars of stored tensors (#1536).
    /// </summary>
    /// <param name="type">The storage type.</param>
    /// <param name="bytes">The tensor bytes, starting at the first element to decode.</param>
    /// <param name="destination">The decoded values.</param>
    /// <exception cref="ArgumentException"><paramref name="bytes"/> holds fewer elements than <paramref name="destination"/>.</exception>
    /// <exception cref="NotSupportedException"><paramref name="type"/> has no host decoder.</exception>
    public static void Decode(DataType type, ReadOnlySpan<byte> bytes, Span<float> destination) => Decode("tensor", type, bytes, destination);

    /// <summary>The value of element <paramref name="index"/> of the raw bytes of a tensor of element type <paramref name="type"/> (no block types).</summary>
    /// <param name="type">The storage type (block size 1).</param>
    /// <param name="bytes">The tensor bytes.</param>
    /// <param name="index">The element index.</param>
    /// <exception cref="NotSupportedException"><paramref name="type"/> is a block type or has no host decoder.</exception>
    public static float DecodeAt(DataType type, ReadOnlySpan<byte> bytes, long index)
    {
        if (type.BlockSize != 1)
        {
            throw new NotSupportedException($"{type} elements cannot be read one at a time.");
        }

        Span<float> one = stackalloc float[1];
        Decode(type, bytes[checked((int)(index * type.BlockBytes))..], one);
        return one[0];
    }

    private static float[] Decode(string name, DataType t, ReadOnlySpan<byte> bytes, long n)
    {
        var f = new float[n];
        Decode(name, t, bytes, f);
        return f;
    }

    private static void Decode(string name, DataType t, ReadOnlySpan<byte> bytes, Span<float> f)
    {
        if (t.BlockSize == 1 && bytes.Length < (long)f.Length * t.BlockBytes)
        {
            throw new ArgumentException($"{name}: {bytes.Length} bytes hold fewer than {f.Length} {t} elements.", nameof(bytes));
        }

        if (t == DataType.F32)
        {
            MemoryMarshal.Cast<byte, float>(bytes)[..f.Length].CopyTo(f);
            return;
        }

        if (Fp8Codec.IsFp8(t))
        {
            Fp8Codec.Decode(t, bytes, f);
            return;
        }

        if (t.BlockSize > 1)
        {
            BlockDecoder.Decode(t, bytes, f);
            return;
        }

        if (t == DataType.BF16)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]) << 16);
            }
        }
        else if (t == DataType.F16)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes[(i * 2)..]);
            }
        }
        else if (t == DataType.F64)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(bytes[(i * 8)..]);
            }
        }
        else if (t == DataType.I8)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = (sbyte)bytes[i];
            }
        }
        else if (t == DataType.U8)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = bytes[i];
            }
        }
        else if (t == DataType.I16)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = BinaryPrimitives.ReadInt16LittleEndian(bytes[(i * 2)..]);
            }
        }
        else if (t == DataType.I32)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = BinaryPrimitives.ReadInt32LittleEndian(bytes[(i * 4)..]);
            }
        }
        else if (t == DataType.U32)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = BinaryPrimitives.ReadUInt32LittleEndian(bytes[(i * 4)..]);
            }
        }
        else if (t == DataType.I64)
        {
            for (int i = 0; i < f.Length; i++)
            {
                f[i] = BinaryPrimitives.ReadInt64LittleEndian(bytes[(i * 8)..]);
            }
        }
        else
        {
            throw new NotSupportedException($"{name}: cannot convert {t} to f32.");
        }
    }
}
