using System.Buffers.Binary;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The group-scaled weight formats of quantized Hugging Face checkpoints (q4z_g32 / q4z_g128, q8z_g32 / q8z_g128, nf4_b64,
/// nvfp4_gs) against a scalar decoding of their documented layouts, on random blocks. The importer-level checks against the
/// libraries' own dequantization are in Sharplight.Import.HuggingFace.Tests.QuantizedImportTests.
/// </summary>
public unsafe class GroupedDequantTests
{
    private static readonly float[] Fp4 = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];

    [Theory]
    [InlineData("q4z_g32", 32)]
    [InlineData("q4z_g128", 128)]
    public void Q4z(string name, int group)
    {
        var rng = new Random(group);
        int blocks = 5;
        var bytes = new byte[blocks * (4 + group / 2)];
        rng.NextBytes(bytes);
        var expected = new float[blocks * group];
        for (int b = 0; b < blocks; b++)
        {
            var block = bytes.AsSpan(b * (4 + group / 2));
            float d = WriteHalf(block, (float)(rng.NextDouble() * 0.02 + 1e-4));
            float z = WriteHalf(block[2..], rng.Next(16));
            for (int i = 0; i < group; i++)
            {
                int run = i / 32;
                int j = i % 32;
                int code = (block[4 + 16 * run + (j & 15)] >> (j < 16 ? 0 : 4)) & 0xF;
                expected[b * group + i] = (code - z) * d;
            }
        }

        Assert.Equal(expected, Decode(DataType.Get(name), bytes));
    }

    [Theory]
    [InlineData("q8z_g32", 32)]
    [InlineData("q8z_g128", 128)]
    public void Q8z(string name, int group)
    {
        var rng = new Random(group + 1);
        int blocks = 5;
        var bytes = new byte[blocks * (4 + group)];
        rng.NextBytes(bytes);
        var expected = new float[blocks * group];
        for (int b = 0; b < blocks; b++)
        {
            var block = bytes.AsSpan(b * (4 + group));
            float d = WriteHalf(block, (float)(rng.NextDouble() * 0.002 + 1e-5));
            float z = WriteHalf(block[2..], rng.Next(256));
            for (int i = 0; i < group; i++)
            {
                expected[b * group + i] = (block[4 + i] - z) * d;
            }
        }

        Assert.Equal(expected, Decode(DataType.Get(name), bytes));
    }

    [Fact]
    public void Nf4()
    {
        var rng = new Random(7);
        int blocks = 4;
        var bytes = new byte[blocks * 36];
        rng.NextBytes(bytes);
        var expected = new float[blocks * 64];
        for (int b = 0; b < blocks; b++)
        {
            var block = bytes.AsSpan(b * 36);
            float d = (float)(rng.NextDouble() * 0.1);
            BinaryPrimitives.WriteSingleLittleEndian(block, d);
            for (int i = 0; i < 64; i++)
            {
                int j = i % 32;
                int code = (block[4 + 16 * (i / 32) + (j & 15)] >> (j < 16 ? 0 : 4)) & 0xF;
                expected[b * 64 + i] = Quant.Nf4Values[code] * d;
            }
        }

        Assert.Equal(expected, Decode(DataType.NF4_B64, bytes));
    }

    [Fact]
    public void Fp4Lookup()
    {
        var rng = new Random(11);
        var bytes = new byte[4 * 36];
        rng.NextBytes(bytes);
        var expected = new float[4 * 64];
        for (int b = 0; b < 4; b++)
        {
            var block = bytes.AsSpan(b * 36);
            float d = (float)(rng.NextDouble() * 0.1);
            BinaryPrimitives.WriteSingleLittleEndian(block, d);
            for (int i = 0; i < 64; i++)
            {
                int j = i % 32;
                int code = (block[4 + 16 * (i / 32) + (j & 15)] >> (j < 16 ? 0 : 4)) & 0xF;
                expected[b * 64 + i] = Quant.Fp4Values[code] * d;
            }
        }

        Assert.Equal(expected, Decode(DataType.FP4_B64, bytes));
    }

    [Fact]
    public void Int8WithF32Absmax()
    {
        var rng = new Random(12);
        var bytes = new byte[4 * 36];
        rng.NextBytes(bytes);
        var expected = new float[4 * 32];
        for (int b = 0; b < 4; b++)
        {
            float d = (float)(rng.NextDouble() * 3);
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(b * 36), d);
            for (int i = 0; i < 32; i++)
            {
                expected[b * 32 + i] = (sbyte)bytes[b * 36 + 4 + i] * d * 7.874015718698502e-3f;
            }
        }

        Assert.Equal(expected, Decode(DataType.Q8A_G32, bytes));
    }

    /// <summary>
    /// q4_1_g64 (MLX affine 4-bit, group 64; #2278): the CPU dequantizer, the managed block decoder and the integer-dot row decoder
    /// against the documented layout, and the same values as the q4_1 blocks the importer wrote before (scale and offset per 32).
    /// </summary>
    [Fact]
    public void Q4WithOffsetInGroupsOf64()
    {
        var rng = new Random(64);
        int blocks = 5;
        var bytes = new byte[blocks * 36];
        var q4_1 = new byte[blocks * 2 * 20];
        rng.NextBytes(bytes);
        var expected = new float[blocks * 64];
        for (int b = 0; b < blocks; b++)
        {
            var block = bytes.AsSpan(b * 36, 36);
            float d = WriteHalf(block, (float)(rng.NextDouble() * 0.02 + 1e-4));
            float m = WriteHalf(block[2..], (float)(rng.NextDouble() * -0.2));
            for (int i = 0; i < 64; i++)
            {
                int run = i / 32;
                int j = i % 32;
                int code = (block[4 + 16 * run + (j & 15)] >> (j < 16 ? 0 : 4)) & 0xF;
                expected[b * 64 + i] = code * d + m;
            }

            for (int run = 0; run < 2; run++)
            {
                var half = q4_1.AsSpan((2 * b + run) * 20, 20);
                block[..4].CopyTo(half);
                block.Slice(4 + 16 * run, 16).CopyTo(half[4..]);
            }
        }

        Assert.Equal(expected, Decode(DataType.Q4_1_G64, bytes));
        Assert.Equal(expected, Decode(DataType.Q4_1, q4_1));
        Assert.Equal(expected, BlockDecoder.Decode(DataType.Q4_1_G64, bytes));

        Assert.True(IntDot.Supports(WeightFormat.Q4_1_G64));
        var u = new byte[blocks * 64];
        var a = new float[blocks * 64 / IntDot.GroupSize];
        var o = new float[blocks * 64 / IntDot.GroupSize];
        fixed (byte* src = bytes, pu = u)
        fixed (float* pa = a, po = o)
        {
            IntDot.Decode(WeightFormat.Q4_1_G64, src, blocks * 64, pu, pa, po);
        }

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], a[i / IntDot.GroupSize] * u[i] + o[i / IntDot.GroupSize]);
        }
    }

    /// <summary>
    /// q8_1_g64 (MLX affine 8-bit / 6-bit, group 64; #2279): the CPU dequantizer and the managed block decoder against the documented
    /// layout. The product of a code and an f16 scale is exact in f32, so a fused multiply-add gives the same bits. q8_1b_g64 holds the
    /// scale and offset as bf16, which reaches scales below f16's normal range.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Q8WithOffsetInGroupsOf64(bool wide)
    {
        var type = wide ? DataType.Q8_1B_G64 : DataType.Q8_1_G64;
        var rng = new Random(65);
        int blocks = 5;
        var bytes = new byte[blocks * 68];
        rng.NextBytes(bytes);
        var expected = new float[blocks * 64];
        for (int b = 0; b < blocks; b++)
        {
            var block = bytes.AsSpan(b * 68, 68);
            float d = (float)(rng.NextDouble() * 0.002 + 1e-5);
            float m = (float)(rng.NextDouble() * -0.2);
            if (wide)
            {
                // A scale below the smallest f16 value.
                d = BFloat16.ToFloat(BFloat16.FromFloat(d * 1e-6f));
                m = BFloat16.ToFloat(BFloat16.FromFloat(m));
                Assert.NotEqual(d, (float)(Half)d);
                BitConverter.TryWriteBytes(block, BFloat16.FromFloat(d));
                BitConverter.TryWriteBytes(block[2..], BFloat16.FromFloat(m));
            }
            else
            {
                d = WriteHalf(block, d);
                m = WriteHalf(block[2..], m);
            }

            for (int i = 0; i < 64; i++)
            {
                expected[b * 64 + i] = block[4 + i] * d + m;
            }
        }

        Assert.Equal(68, type.BlockBytes);
        Assert.Equal(expected, Decode(type, bytes));
        Assert.Equal(expected, BlockDecoder.Decode(type, bytes));
        IntDotDecodes(wide ? WeightFormat.Q8_1B_G64 : WeightFormat.Q8_1_G64, bytes, expected, smallCodes: false);
    }

    /// <summary>
    /// q6_1_g64 (MLX affine 6-bit, group 64; #2409): { f16 d; f16 m; ql[32]; qh[16] }, code j = nibble j / 32 of ql[j % 32] | bits
    /// 2 * (j / 16) of qh[j % 16] &lt;&lt; 4; the CPU dequantizer, the managed block decoder and the integer-dot decoder against the layout.
    /// </summary>
    [Fact]
    public void Q6WithOffsetInGroupsOf64()
    {
        var rng = new Random(66);
        int blocks = 5;
        var bytes = new byte[blocks * 52];
        rng.NextBytes(bytes);
        var expected = new float[blocks * 64];
        var codes = new int[64];
        for (int b = 0; b < blocks; b++)
        {
            var block = bytes.AsSpan(b * 52, 52);
            float d = WriteHalf(block, (float)(rng.NextDouble() * 0.004 + 1e-4));
            float m = WriteHalf(block[2..], (float)(rng.NextDouble() * -0.2));
            // Pack independent codes (the last block: all 63) the way the importer does.
            block[4..].Clear();
            for (int j = 0; j < 64; j++)
            {
                codes[j] = b == blocks - 1 ? 63 : rng.Next(64);
                block[4 + (j & 31)] |= (byte)((codes[j] & 15) << (4 * (j >> 5)));
                block[36 + (j & 15)] |= (byte)((codes[j] >> 4) << (2 * (j >> 4)));
                expected[b * 64 + j] = codes[j] * d + m;
            }
        }

        Assert.Equal(52, DataType.Q6_1_G64.BlockBytes);
        Assert.Equal(expected, Decode(DataType.Q6_1_G64, bytes));
        Assert.Equal(expected, BlockDecoder.Decode(DataType.Q6_1_G64, bytes));
        IntDotDecodes(WeightFormat.Q6_1_G64, bytes, expected, smallCodes: true);
    }

    /// <summary>The integer-dot decoder of <paramref name="format"/> gives a · u + b = <paramref name="expected"/> bit for bit (d · u is exact in f32).</summary>
    private static void IntDotDecodes(WeightFormat format, byte[] bytes, float[] expected, bool smallCodes)
    {
        Assert.True(IntDot.Supports(format));
        Assert.Equal(smallCodes, IntDot.HasSmallCodes(format));
        var u = new byte[expected.Length];
        var a = new float[expected.Length / IntDot.GroupSize];
        var o = new float[expected.Length / IntDot.GroupSize];
        fixed (byte* src = bytes, pu = u)
        fixed (float* pa = a, po = o)
        {
            IntDot.Decode(format, src, expected.Length, pu, pa, po);
        }

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], MathF.FusedMultiplyAdd(a[i / IntDot.GroupSize], u[i], o[i / IntDot.GroupSize]));
        }
    }

    [Fact]
    public void TernaryWithF32Scale()
    {
        var rng = new Random(13);
        var bytes = new byte[3 * 36];
        rng.NextBytes(bytes);
        var expected = new float[3 * 128];
        for (int b = 0; b < 3; b++)
        {
            float d = (float)(rng.NextDouble() * 3);
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(b * 36), d);
            for (int i = 0; i < 128; i++)
            {
                int code = (bytes[b * 36 + 4 + i % 32] >> (6 - 2 * (i / 32))) & 3;
                expected[b * 128 + i] = (code - 1) * d;
            }
        }

        Assert.Equal(expected, Decode(DataType.Q2S_G128, bytes));
    }

    [Fact]
    public void Nvfp4WithGlobalScale()
    {
        var rng = new Random(9);
        int blocks = 4;
        var bytes = new byte[blocks * 40];
        rng.NextBytes(bytes);
        var expected = new float[blocks * 64];
        for (int b = 0; b < blocks; b++)
        {
            var block = bytes.AsSpan(b * 40);
            float g = (float)(rng.NextDouble() * 0.01 + 1e-4);
            BinaryPrimitives.WriteSingleLittleEndian(block, g);
            for (int s = 0; s < 4; s++)
            {
                block[4 + s] = (byte)rng.Next(0x7F);   // UE4M3 without NaN
                float scale = Ue4m3(block[4 + s]) * g;
                for (int i = 0; i < 16; i++)
                {
                    int code = (block[8 + 8 * s + (i & 7)] >> (i < 8 ? 0 : 4)) & 0xF;
                    float value = Fp4[code & 7] * ((code & 8) != 0 ? -1 : 1);
                    expected[b * 64 + 16 * s + i] = value * scale;
                }
            }
        }

        var actual = Decode(DataType.NVFP4_GS, bytes);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 0f);
        }
    }

    /// <summary>The UE4M3 value of a byte (E4M3 without sign: bias 7, subnormals at exponent 0).</summary>
    private static float Ue4m3(int x)
    {
        int e = (x >> 3) & 15;
        int m = x & 7;
        return e == 0 ? m / 512f : (1 + m / 8f) * MathF.Pow(2, e - 7);
    }

    private static float WriteHalf(Span<byte> destination, float value)
    {
        var half = (Half)value;
        BinaryPrimitives.WriteHalfLittleEndian(destination, half);
        return (float)half;
    }

    private static float[] Decode(DataType type, byte[] bytes)
    {
        var format = Quant.FormatOf(type)!.Value;
        long count = bytes.Length / type.BlockBytes * type.BlockSize;
        var result = new float[count];
        fixed (byte* src = bytes)
        fixed (float* dst = result)
        {
            Quant.Dequantize(format, src, count, dst);
        }

        return result;
    }
}
