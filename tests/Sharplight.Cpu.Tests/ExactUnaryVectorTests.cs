namespace Sharplight.Cpu.Tests;

/// <summary>
/// The correctly rounded unary kernels (<see cref="ExactUnaryVectorLoops"/>) give the scalar loop's bits on every vector tier, tails and
/// special values included. Run under <c>SHARPLIGHT_CPU_ISA=v128</c> (the 128-bit path Arm64 takes) and <c>scalar</c> as well.
/// </summary>
public class ExactUnaryVectorTests
{
    private static readonly float[] Specials =
        [0f, -0f, 1f, -1f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.Epsilon, -float.Epsilon, float.MaxValue, 1e-40f, 2f];

    public static TheoryData<int, int> Cases()
    {
        var d = new TheoryData<int, int>();
        foreach (int k in new[] { 0, 1, 2, 3, 4, 5 })
        {
            foreach (int n in new[] { 1, 3, 4, 7, 8, 15, 16, 17, 37, 64, 67 })
            {
                d.Add(k, n);
            }
        }
        return d;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public unsafe void MatchesScalarBits(int kind, int n)
    {
        var (k, f) = kind switch
        {
            0 => (UnaryKind.Abs, (Func<float, float>)MathF.Abs),
            1 => (UnaryKind.Neg, v => -v),
            2 => (UnaryKind.Square, v => v * v),
            3 => (UnaryKind.Sqrt, MathF.Sqrt),
            4 => (UnaryKind.Recip, v => 1f / v),
            _ => (UnaryKind.Rsqrt, v => 1f / MathF.Sqrt(v)),
        };
        var x = Kit.Rand(n, 900 + kind, 10f);
        for (int i = 0; i < n; i += 3)
        {
            x[i] = Specials[(i / 3) % Specials.Length];
        }
        var y = new float[n];
        fixed (float* px = x, py = y)
        {
            ScalarMath.Unary(k, px, py, n, 1f, 0f);
        }
        for (int i = 0; i < n; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(f(x[i])) == BitConverter.SingleToInt32Bits(y[i]) || (float.IsNaN(f(x[i])) && float.IsNaN(y[i])),
                $"{k}({x[i]}) = {y[i]}, expected {f(x[i])} (tier {CpuIsa.Name(CpuIsa.Level)})");
        }
    }
}
