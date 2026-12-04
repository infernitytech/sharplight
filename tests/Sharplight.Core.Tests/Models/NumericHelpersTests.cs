using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Core.Tests.Models;

/// <summary>The shared numeric helpers of #1536: bfloat16 rounding, E2M1, span decoding, RoPE row permutation and 2-D transposes.</summary>
public sealed class NumericHelpersTests
{
    [Theory]
    [InlineData(0x3F80_0000u, (ushort)0x3F80)] // 1.0
    [InlineData(0x3F80_8000u, (ushort)0x3F80)] // tie, even stays
    [InlineData(0x3F81_8000u, (ushort)0x3F82)] // tie, odd rounds up
    [InlineData(0x3F80_8001u, (ushort)0x3F81)] // above the tie
    [InlineData(0x7F7F_FFFFu, (ushort)0x7F80)] // max float rounds to +inf
    [InlineData(0xFF80_0000u, (ushort)0xFF80)] // -inf
    [InlineData(0x7F80_0001u, (ushort)0x7FC0)] // NaN with a low payload stays NaN (no rounding into inf)
    [InlineData(0xFFC1_2345u, (ushort)0xFFC1)] // negative quiet NaN keeps sign and top payload
    public void BFloat16_RoundsToNearestEvenAndQuietsNaN(uint bits, ushort expected)
    {
        Assert.Equal(expected, BFloat16.FromBits(bits));
        Assert.Equal(expected, BFloat16.FromFloat(BitConverter.UInt32BitsToSingle(bits)));
    }

    [Fact]
    public void BFloat16_RoundAndEncode()
    {
        Assert.Equal(1f, BFloat16.Round(1.001f));
        Assert.True(float.IsNaN(BFloat16.Round(float.NaN)));
        var bytes = new byte[4];
        BFloat16.Encode([1.5f, -2f], bytes);
        Assert.Equal(new byte[] { 0xC0, 0x3F, 0x00, 0xC0 }, bytes);
        Assert.Equal(-2f, BFloat16.ToFloat(BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(2))));
    }

    [Fact]
    public void Fp8Codec_E2m1Table()
    {
        Assert.Equal([0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f], Fp8Codec.E2m1Values[..8].ToArray());
        Assert.True(float.IsNegative(Fp8Codec.E2m1(8)));
        Assert.Equal(-6f, Fp8Codec.E2m1(0xF));
        Assert.Equal(6f, Fp8Codec.E2m1(0x17)); // only the low 4 bits count
    }

    [Fact]
    public void Decode_Span_MatchesWholeTensorDecode()
    {
        var bf16 = new byte[] { 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40 };
        var three = new float[2];
        WeightValues.Decode(DataType.BF16, bf16.AsSpan(2), three);
        Assert.Equal([2f, 3f], three);
        Assert.Equal(3f, WeightValues.DecodeAt(DataType.BF16, bf16, 2));
        Assert.Throws<ArgumentException>(() => WeightValues.Decode(DataType.BF16, bf16.AsSpan(4), new float[2]));

        var block = new byte[DataType.Q8_0.BlockBytes];
        BinaryPrimitives.WriteHalfLittleEndian(block, (Half)0.25f);
        for (int i = 0; i < 32; i++)
        {
            block[2 + i] = (byte)(i - 16);
        }

        var values = new float[32];
        WeightValues.Decode(DataType.Q8_0, block, values);
        Assert.Equal(BlockDecoder.Decode(DataType.Q8_0, block), values);
        Assert.Throws<NotSupportedException>(() => WeightValues.DecodeAt(DataType.Q8_0, block, 0));

        var e4m3 = new float[2];
        WeightValues.Decode(DataType.F8E4M3, [0x38, 0xC0, 0x00], e4m3);
        Assert.Equal([1f, -2f], e4m3);
    }

    [Fact]
    public void RopePermutation_RowMapsAreInverse()
    {
        // One head of 4 rows: interleaved [a0 b0 a1 b1] -> rotate-half [a0 a1 b0 b1].
        Assert.Equal([0, 2, 1, 3, 4, 6, 5, 7], RopePermutation.RotateHalfRows(2, 4));
        Assert.Equal([0, 2, 1, 3, 4, 6, 5, 7], RopePermutation.InterleavedRows(2, 4));
        var half = RopePermutation.RotateHalfRows(3, 8);
        var inter = RopePermutation.InterleavedRows(3, 8);
        for (int r = 0; r < half.Length; r++)
        {
            Assert.Equal(r, half[inter[r]]);
        }
    }

    [Fact]
    public void RopePermutation_ReordersWholeRows()
    {
        // 2 heads x 4 rows x 2 columns of f32; row r holds (r, r).
        var data = new float[16];
        for (int r = 0; r < 8; r++)
        {
            data[2 * r] = r;
            data[2 * r + 1] = r;
        }

        var w = Matrix(DataType.F32, Bytes(data), 8, 2);
        var halfOrder = RopePermutation.ToRotateHalf(w, 2, "q");
        Assert.Equal("q", halfOrder.Name);
        Assert.Equal([0f, 0f, 2f, 2f, 1f, 1f, 3f, 3f, 4f, 4f, 6f, 6f, 5f, 5f, 7f, 7f], Floats(halfOrder));
        Assert.Equal(data, Floats(RopePermutation.ToInterleaved(halfOrder, 2)));
        Assert.Throws<ArgumentException>(() => RopePermutation.ToRotateHalf(w, 3));
    }

    [Fact]
    public void Transpose2D_KeepsElementTypesAndDecodesBlocks()
    {
        // [2, 3] f16 -> [3, 2] f16.
        var halves = new byte[12];
        for (int i = 0; i < 6; i++)
        {
            BinaryPrimitives.WriteHalfLittleEndian(halves.AsSpan(2 * i), (Half)i);
        }

        var t = WeightTransforms.Transpose2D(Matrix(DataType.F16, halves, 2, 3), "t");
        Assert.Equal(DataType.F16, t.Type);
        Assert.Equal(new Shape(3, 2), t.Shape);
        Assert.Equal([0f, 3f, 1f, 4f, 2f, 5f], WeightValues.ReadFloats(t));

        // [1, 32] Q8_0 -> [32, 1] f32 (or bf16).
        var block = new byte[DataType.Q8_0.BlockBytes];
        BinaryPrimitives.WriteHalfLittleEndian(block, (Half)1f);
        for (int i = 0; i < 32; i++)
        {
            block[2 + i] = (byte)i;
        }

        var q = Matrix(DataType.Q8_0, block, 1, 32);
        var f32 = WeightTransforms.Transpose2D(q, "f");
        Assert.Equal(DataType.F32, f32.Type);
        Assert.Equal(new Shape(32, 1), f32.Shape);
        Assert.Equal(BlockDecoder.Decode(DataType.Q8_0, block), Floats(f32));
        Assert.Equal(DataType.BF16, WeightTransforms.Transpose2D(q, "b", DataType.BF16).Type);
        Assert.Equal(BlockDecoder.Decode(DataType.Q8_0, block), WeightValues.ReadFloats(WeightTransforms.Transpose2D(q, "b", DataType.BF16)));
    }

    [Fact]
    public void TransposeColumns_TakesAColumnSlice()
    {
        // [2, 3] = [[0 1 2] [3 4 5]], columns 1..2 transposed -> [[1 4] [2 5]].
        var w = Matrix(DataType.F32, Bytes([0f, 1f, 2f, 3f, 4f, 5f]), 2, 3);
        var t = WeightTransforms.TransposeColumnsF32(w, "c", 2, 3, 1, 2);
        Assert.Equal(new Shape(2, 2), t.Shape);
        Assert.Equal([1f, 4f, 2f, 5f], Floats(t));
        Assert.Equal([0f, 3f, 1f, 4f, 2f, 5f], WeightTransforms.Transpose([0f, 1f, 2f, 3f, 4f, 5f], 2, 3));
        Assert.Throws<ArgumentException>(() => WeightTransforms.Transpose([0f, 1f, 2f], 2, 3));
    }

    private static WeightInfo Matrix(DataType type, byte[] bytes, long rows, long columns)
        => new() { Name = "w", Type = type, Shape = new Shape(rows, columns), Source = new MemoryWeightSource(bytes) };

    private static float[] Floats(WeightInfo w)
    {
        using var pooled = w.ReadPooled();
        return MemoryMarshal.Cast<byte, float>(pooled.Span).ToArray();
    }

    private static byte[] Bytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
}
