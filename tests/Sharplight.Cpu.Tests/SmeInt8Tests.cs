namespace Sharplight.Cpu.Tests;

/// <summary>
/// The native SME int8 kernel (#1803, <see cref="SmeInt8"/>, <c>native/sharplight_cpu</c>): exact int32 sums over all of K (the column
/// share of <see cref="DynamicInt8MatMulOp"/> on it: <see cref="NativeInt8ShareTests"/>). Skipped where the library or SME is missing (everything but Apple M4 and later with
/// the library built). In the non-parallel collection because it sets process-wide statics.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class SmeInt8Tests
{
    /// <summary>
    /// The kernel against a scalar int32 reference: edge rows and columns, a column range starting past 0, extreme codes (-128 · -128 over
    /// K = 4096, sums up to 2^26, still exact as f32 here because they are multiples of 2^14) and nothing written outside the range.
    /// </summary>
    [Theory]
    [InlineData(1, 1, 4, 0, 1, false)]
    [InlineData(37, 70, 96, 0, 70, false)]
    [InlineData(37, 70, 96, 32, 64, false)]
    [InlineData(100, 45, 256, 32, 45, false)]
    [InlineData(17, 33, 4096, 0, 33, true)]
    public unsafe void Sums_are_exact_int32_over_all_of_k(int m, int n, int k, int n0, int n1, bool extreme)
    {
        Assert.SkipUnless(SmeInt8.Available, $"SME int8 kernel unavailable: {SmeInt8.UnavailableReason}");
        var rng = new Random(1803);
        var a = new sbyte[m * k];
        var w = new sbyte[n * k];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = extreme ? (sbyte)-128 : (sbyte)rng.Next(-128, 128);
        }

        for (int i = 0; i < w.Length; i++)
        {
            w[i] = extreme ? (sbyte)(i % 3 == 0 ? 127 : -128) : (sbyte)rng.Next(-128, 128);
        }

        var pa = new sbyte[SmeInt8.PackedBytes(m, k)];
        var pb = new sbyte[SmeInt8.PackedBytes(n, k)];
        int ldc = n + 3;
        var c = new float[(m + 1) * ldc];
        Array.Fill(c, -1.5f);
        fixed (sbyte* ap = a, wp = w, pap = pa, pbp = pb)
        {
            fixed (float* cp = c)
            {
                for (int i = 0; i < m; i++)
                {
                    SmeInt8.PackRow(ap + i * k, i, k, pap);
                }

                SmeInt8.PackB(wp, k, n, k, pbp);
                SmeInt8.Gemm(pap, m, k, pbp, n0, n1, cp, ldc);
            }
        }

        for (int i = 0; i <= m; i++)
        {
            for (int j = 0; j < ldc; j++)
            {
                float expected = -1.5f;
                if (i < m && j >= n0 && j < n1)
                {
                    int sum = 0;
                    for (int q = 0; q < k; q++)
                    {
                        sum += a[i * k + q] * w[j * k + q];
                    }

                    expected = sum;
                }

                Assert.True(c[i * ldc + j] == expected, $"c[{i}, {j}] = {c[i * ldc + j]}, expected {expected}");
            }
        }
    }
}
