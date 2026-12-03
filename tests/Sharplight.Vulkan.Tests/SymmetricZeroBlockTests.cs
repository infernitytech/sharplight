using Sharplight.Models;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Tests;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Symmetric integer weights (<c>WeightInfo.SymmetricZero</c>: every Q4Z_G32 / Q8Z_G32 zero point the midpoint code, #1314). Metal reads them as
/// Q4_0 / Q8_0 blocks (<see cref="SymmetricBlockSource"/>); the products must match the CPU's Q4Z / Q8Z products. Other providers keep the
/// stored blocks, so there the case checks the unchanged path.
/// </summary>
public sealed class SymmetricZeroBlockTests
{
    public static IEnumerable<object[]> Cases()
        => from fmt in new[] { "q4z_g32", "q8z_g32" } from t in new[] { 1, 5, 64 } select new object[] { fmt, t };

    [Theory]
    [MemberData(nameof(Cases))]
    public void ProductsMatchTheStoredBlocks(string fmt, int t)
    {
        Gpu.Require();
        const int K = 1024;
        const int N = 136;
        var type = DataType.Get(fmt);
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        tg.Weights["w"] = new WeightInfo
        {
            Name = "w", Type = type, Shape = new Shape(N, K), Source = new MemSource(SymmetricBytes(type, (long)N * K, 7)), SymmetricZero = true,
        };
        tg.B.Output("y", tg.B.MatMul(x, tg.B.Weight("w")));
        var g = tg.B.Build();
        var step = new Step(t, 0, (x, Rnd.ExactInt8((long)t * K, 3)));
        var reference = Diff.RunCpu(g, [step])[0];
        double rms = Math.Sqrt(reference.Sum(v => (double)v * v) / reference.Length);
        // GEMMs from 17 rows read the weights rounded to f16 (d * (q - z) needs up to 14 mantissa bits)
        Diff.Check($"SymmetricZero.{fmt}", g, step, atol: t > 16 ? 2e-3 * rms : Math.Max(2e-3, 2e-5 * rms), rtol: 1e-3, what: $"T={t}");
    }

    [Theory]
    [InlineData("q4z_g32")]
    [InlineData("q8z_g32")]
    public void SourceReadsTheSameValuesAsQ4_0OrQ8_0(string fmt)
    {
        var from = DataType.Get(fmt);
        const long n = 32L * 40000; // more than one 16K-block chunk
        byte[] stored = SymmetricBytes(from, n, 11);
        var source = new SymmetricBlockSource(new MemSource(stored), from);
        var to = SymmetricBlockSource.Target(from)!;
        Assert.Equal(to.ByteSize(n), source.ByteLength);
        byte[] all = new byte[source.ByteLength];
        source.Read(0, all);
        for (long b = 0; b < n / 32; b++)
        {
            for (int i = 0; i < 32; i++)
            {
                Assert.Equal(StoredValue(from, stored, b, i), ConvertedValue(to, all, b, i));
            }
        }

        // reads at offsets inside blocks and across chunks return the same bytes
        foreach (var (offset, length) in new (long, int)[] { (7, 100), (to.BlockBytes * 16383L - 5, 3 * to.BlockBytes + 9), (all.Length - 13, 13) })
        {
            byte[] part = new byte[length];
            source.Read(offset, part);
            Assert.Equal(all.AsSpan((int)offset, length).ToArray(), part);
        }
    }

    /// <summary>Random blocks of <paramref name="type"/> with the midpoint zero point (8 or 128) in every block.</summary>
    private static byte[] SymmetricBytes(DataType type, long n, int seed)
    {
        byte[] bytes = Rnd.WeightBytes(type, n, seed, 1f);
        Half zero = (Half)(type == DataType.Q4Z_G32 ? 8 : 128);
        for (long o = 0; o < bytes.Length; o += type.BlockBytes)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan((int)o + 2, 2), zero);
        }

        return bytes;
    }

    private static float StoredValue(DataType type, byte[] bytes, long block, int i)
    {
        int o = (int)(block * type.BlockBytes);
        float d = (float)BitConverter.ToHalf(bytes, o);
        float z = (float)BitConverter.ToHalf(bytes, o + 2);
        int q = type == DataType.Q4Z_G32 ? (i < 16 ? bytes[o + 4 + i] & 15 : bytes[o + 4 + i - 16] >> 4) : bytes[o + 4 + i];
        return (q - z) * d;
    }

    private static float ConvertedValue(DataType type, byte[] bytes, long block, int i)
    {
        int o = (int)(block * type.BlockBytes);
        float d = (float)BitConverter.ToHalf(bytes, o);
        return type == DataType.Q4_0
            ? ((i < 16 ? bytes[o + 2 + i] & 15 : bytes[o + 2 + i - 16] >> 4) - 8) * d
            : (sbyte)bytes[o + 2 + i] * d;
    }
}
