namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="Simd.Dot4x2"/> must give each token exactly what <see cref="Simd.Dot4"/> gives it: MatMul / MatMulId / CodebookMatMul and
/// decode attention pair rows with it and run an odd row through <see cref="Simd.Dot4"/>, so a row's product would otherwise depend on its
/// position in the pass (#916: split MoE expert banks differed by one ulp on AVX-512, where the two kernels summed in different orders).
/// Run under <c>SHARPLIGHT_CPU_ISA=avx2</c> / <c>v128</c> / <c>scalar</c> and on Arm64 for the other tiers.
/// </summary>
public sealed unsafe class SimdDotTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(16)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(48)]
    [InlineData(64)]
    [InlineData(100)]
    [InlineData(1024)]
    [InlineData(4099)]
    public void Dot4x2GivesEachTokenItsDot4(int n)
    {
        var rnd = new Random(916 + n);
        float[] Rand() => Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        float[] x0 = Rand(), x1 = Rand(), w0 = Rand(), w1 = Rand(), w2 = Rand(), w3 = Rand();
        float[] pair = new float[8], single0 = new float[4], single1 = new float[4];
        fixed (float* a = x0, b = x1, p0 = w0, p1 = w1, p2 = w2, p3 = w3, r = pair, s0 = single0, s1 = single1)
        {
            Simd.Dot4x2(a, b, p0, p1, p2, p3, n, r);
            Simd.Dot4(a, p0, p1, p2, p3, n, s0);
            Simd.Dot4(b, p0, p1, p2, p3, n, s1);
        }

        Assert.Equal(single0.Concat(single1).Select(BitConverter.SingleToInt32Bits), pair.Select(BitConverter.SingleToInt32Bits));
    }
}
