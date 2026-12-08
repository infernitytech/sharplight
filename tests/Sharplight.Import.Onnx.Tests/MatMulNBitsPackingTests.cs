using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// <c>MatMulNBits</c> 4-bit weights with zero points (#2354): <c>block_size</c> 64 packs into <see cref="DataType.Q4_1_G64"/> (one d, m pair
/// per 64 values) and decodes to the same values as the Q4_1 packing and as q · s - z · s; other block sizes stay Q4_1.
/// </summary>
public class MatMulNBitsPackingTests
{
    [Theory]
    [InlineData(64, 128, "q4_1_g64")]
    [InlineData(64, 96, "q4_1")]   // the row does not end on a group of 64
    [InlineData(32, 128, "q4_1")]
    [InlineData(128, 128, "q4_1")]
    public void BlockSizeSelectsTheFormat(long blockSize, long k, string type)
    {
        Assert.Equal(DataType.Get(type), MatMulNBitsPacking.TargetType(k, 4, blockSize, hasZeroPoints: true, allowRounding: true));
    }

    [Fact]
    public void Group64DecodesLikeQ4_1()
    {
        const long N = 3;
        const long K = 192;
        const long BlockSize = 64;
        const long Blocks = K / BlockSize;
        var random = new Random(2354);
        var codes = new byte[N * K / 2];
        random.NextBytes(codes);
        var zeroPoints = new byte[N * ((Blocks + 1) / 2)];
        random.NextBytes(zeroPoints);
        double[] scales = [.. Enumerable.Range(0, (int)(N * Blocks)).Select(_ => (double)(Half)(random.NextDouble() * 0.1 + 0.001))];

        byte[] g64 = MatMulNBitsPacking.Pack(DataType.Q4_1_G64, codes, scales, zeroPoints, N, K, 4, BlockSize);
        byte[] q41 = MatMulNBitsPacking.Pack(DataType.Q4_1, codes, scales, zeroPoints, N, K, 4, BlockSize);
        Assert.Equal(DataType.Q4_1_G64.ByteSize(N * K), g64.Length);
        float[] values = Decode(g64, values: 64, headBytes: 36);
        Assert.Equal(Decode(q41, values: 32, headBytes: 20), values);

        for (long r = 0; r < N; r++)
        {
            for (long k = 0; k < K; k++)
            {
                long block = k / BlockSize;
                int q = (codes[(r * K + k) / 2] >> (int)(4 * (k & 1))) & 0xF;
                int z = (zeroPoints[r * ((Blocks + 1) / 2) + block / 2] >> (int)(4 * (block & 1))) & 0xF;
                float s = (float)scales[r * Blocks + block];
                Assert.Equal((float)(Half)s * q + (float)(Half)(-z * s), values[r * K + k], 1e-6f);
            }
        }
    }

    /// <summary>Q4_1 (20-byte blocks of 32) and Q4_1_G64 (36-byte blocks of 64): f16 d, f16 m, then per 32 values 16 bytes with value j in the
    /// low nibble and j + 16 in the high nibble of byte j.</summary>
    private static float[] Decode(byte[] data, int values, int headBytes)
    {
        var result = new float[data.Length / headBytes * values];
        for (int b = 0; b < data.Length / headBytes; b++)
        {
            var block = data.AsSpan(b * headBytes, headBytes);
            float d = (float)BitConverter.ToHalf(block);
            float m = (float)BitConverter.ToHalf(block[2..]);
            for (int i = 0; i < values; i++)
            {
                int run = i / 32;
                int j = i % 32;
                int q = (block[4 + run * 16 + j % 16] >> (j < 16 ? 0 : 4)) & 0xF;
                result[b * values + i] = q * d + m;
            }
        }

        return result;
    }
}
