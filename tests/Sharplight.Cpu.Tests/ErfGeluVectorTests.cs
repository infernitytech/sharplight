namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="UnaryKind.Gelu"/> and <see cref="UnaryKind.Erf"/> on every vector tier (#1446: NEON loops with padded tails): within their
/// documented error of the double-precision reference, and on NEON every value's result is the same wherever a range starts or ends
/// (GEMM epilogues run GELU per tile row). Run under <c>SHARPLIGHT_CPU_ISA=v128</c> and <c>scalar</c> as well.
/// </summary>
public class ErfGeluVectorTests
{
    private static readonly int[] Lengths = [1, 3, 4, 5, 7, 8, 15, 16, 17, 37, 67];

    private static unsafe float[] Run(UnaryKind k, float[] x, int start, int count)
    {
        var y = new float[count];
        fixed (float* px = x, py = y)
        {
            ScalarMath.Unary(k, px + start, py, count, 1f, 0f);
        }

        return y;
    }

    private static float[] Inputs(int n)
    {
        var x = Kit.Rand(n, 1446, 8f);
        float[] specials = [0f, -0f, 8f, -8f, 3.9f, -3.9f, 1e-20f, 0.5f];
        for (int i = 0; i < specials.Length && i * 5 < n; i++)
        {
            x[i * 5] = specials[i];
        }

        return x;
    }

    [Theory]
    [InlineData((int)UnaryKind.Gelu, 1e-6)]
    [InlineData((int)UnaryKind.Erf, 3e-7)]
    public void MatchesTheDoubleReference(int kind, double tolerance)
    {
        foreach (int n in Lengths)
        {
            var x = Inputs(n);
            var y = Run((UnaryKind)kind, x, 0, n);
            for (int i = 0; i < n; i++)
            {
                double v = x[i];
                double expected = (UnaryKind)kind == UnaryKind.Gelu ? 0.5 * v * (1 + ScalarMath.Erf(v / Math.Sqrt(2))) : ScalarMath.Erf(v);
                Assert.True(Math.Abs(y[i] - expected) <= tolerance, $"n {n} x {x[i]}: {y[i]} vs {expected}");
            }
        }
    }

    [Theory]
    [InlineData((int)UnaryKind.Gelu)]
    [InlineData((int)UnaryKind.Erf)]
    public void NeonResultsDoNotDependOnPosition(int kind)
    {
        Assert.SkipUnless(CpuIsa.UseNeon && !CpuIsa.Use256, "position independence is a NEON property (x86 keeps its scalar tails)");
        var x = Inputs(67);
        var whole = Run((UnaryKind)kind, x, 0, x.Length);
        for (int start = 0; start < 9; start++)
        {
            foreach (int n in Lengths)
            {
                if (start + n > x.Length)
                {
                    continue;
                }

                var part = Run((UnaryKind)kind, x, start, n);
                for (int i = 0; i < n; i++)
                {
                    Assert.Equal(BitConverter.SingleToInt32Bits(whole[start + i]), BitConverter.SingleToInt32Bits(part[i]));
                }
            }
        }
    }
}
