using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Core.Tests.Models;

/// <summary>The shared host-side weight helpers every importer uses (#1528): decoding to f32, f32 conversion and weight-norm folding.</summary>
public sealed class WeightValuesTests
{
    [Fact]
    public void ReadFloats_DecodesElementTypes()
    {
        Assert.Equal([1.5f, -2f], WeightValues.ReadFloats(Weight(DataType.F32, Bytes([1.5f, -2f]), 2)));
        Assert.Equal([1.5f, -2f], WeightValues.ReadFloats(Weight(DataType.F16, [.. Halves(1.5f), .. Halves(-2f)], 2)));
        Assert.Equal([1.5f, -2f], WeightValues.ReadFloats(Weight(DataType.BF16, [0xC0, 0x3F, 0x00, 0xC0], 2)));
        Assert.Equal([-3f, 7f], WeightValues.ReadFloats(Weight(DataType.I8, [0xFD, 0x07], 2)));
        var f64 = new byte[16];
        BinaryPrimitives.WriteDoubleLittleEndian(f64, 0.25);
        BinaryPrimitives.WriteDoubleLittleEndian(f64.AsSpan(8), -4);
        Assert.Equal([0.25f, -4f], WeightValues.ReadFloats(Weight(DataType.F64, f64, 2)));
    }

    [Fact]
    public void ReadFloats_DecodesFp8AndBlockTypes()
    {
        // E4M3FN 0x38 = 1.0, 0xC0 = -2.0.
        Assert.Equal([1f, -2f], WeightValues.ReadFloats(Weight(DataType.F8E4M3, [0x38, 0xC0], 2)));

        // One Q8_0 block: scale 0.5 (f16), values 0..31.
        var block = new byte[DataType.Q8_0.BlockBytes];
        BinaryPrimitives.WriteHalfLittleEndian(block, (Half)0.5f);
        for (int i = 0; i < 32; i++)
        {
            block[2 + i] = (byte)i;
        }

        var values = WeightValues.ReadFloats(Weight(DataType.Q8_0, block, 32));
        Assert.Equal(BlockDecoder.Decode(DataType.Q8_0, block), values);
        Assert.Equal(15.5f, values[31]);
    }

    [Fact]
    public void ReadFloats_RangeAndMap()
    {
        var w = Weight(DataType.BF16, [0x80, 0x3F, 0x00, 0x40, 0x40, 0x40], 3);
        Assert.Equal([2f, 3f], WeightValues.ReadFloats(w, 1, 2));
        Assert.Equal([2f, 3f, 4f], WeightValues.ReadFloats(w, v => v + 1));
        Assert.Throws<NotSupportedException>(() => WeightValues.ReadFloats(Weight(DataType.I8, [1, 2], 2), 0, 2));
    }

    [Fact]
    public void ToF32_Reshapes()
    {
        var w = WeightValues.ToF32(Weight(DataType.F16, [.. Halves(1f), .. Halves(2f), .. Halves(3f), .. Halves(4f)], 4), "x", new Shape(2, 2));
        Assert.Equal(DataType.F32, w.Type);
        Assert.Equal(new Shape(2, 2), w.Shape);
        Assert.Equal([1f, 2f, 3f, 4f], MemoryMarshal.Cast<byte, float>(w.ReadArray()).ToArray());
        Assert.Throws<ArgumentException>(() => WeightValues.ToF32(w, "y", new Shape(3)));
    }

    [Fact]
    public void WeightNormFolding_FoldsPerRow()
    {
        // Two rows: v = [3, 4] (norm 5) with g = 10, v = [0, 2] (norm 2) with g = 1.
        var gain = Weight(DataType.F32, Bytes([10f, 1f]), 2);
        var direction = new WeightInfo { Name = "v", Type = DataType.F32, Shape = new Shape(2, 2), Source = new MemoryWeightSource(Bytes([3f, 4f, 0f, 2f])) };
        var folded = WeightNormFolding.Fold(gain, direction, "w");
        Assert.Equal([6f, 8f, 0f, 1f], MemoryMarshal.Cast<byte, float>(folded.ReadArray()).ToArray());

        var sum = WeightNormFolding.Sum(gain, Weight(DataType.F16, [.. Halves(1f), .. Halves(2f)], 2), "b");
        Assert.Equal([11f, 3f], MemoryMarshal.Cast<byte, float>(sum.ReadArray()).ToArray());
    }

    private static WeightInfo Weight(DataType type, byte[] bytes, long elements)
        => new() { Name = "w", Type = type, Shape = new Shape(elements), Source = new MemoryWeightSource(bytes) };

    private static byte[] Bytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    private static byte[] Halves(float value)
    {
        var bytes = new byte[2];
        BinaryPrimitives.WriteHalfLittleEndian(bytes, (Half)value);
        return bytes;
    }
}
