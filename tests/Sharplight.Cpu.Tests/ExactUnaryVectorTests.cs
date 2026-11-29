namespace Sharplight.Cpu.Tests;

/// <summary>
/// The correctly rounded and selecting unary kernels (<see cref="ExactUnaryVectorLoops"/>, the exact kinds of <see cref="LaneUnaryLoops"/>)
/// give the scalar loop's bits on every vector tier, tails and special values included; the ELU family (<see cref="VectorExp"/>) stays
/// within a few ulp of it. Run under <c>SHARPLIGHT_CPU_ISA=v128</c> (the 128-bit path Arm64 takes) and <c>scalar</c> as well.
/// </summary>
public class ExactUnaryVectorTests
{
    private static readonly float[] Specials =
    [
        0f, -0f, 1f, -1f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.Epsilon, -float.Epsilon, float.MaxValue, 1e-40f, 2f,
        0.5f, -0.5f, 1.5f, -2.5f, 8388607.5f, -8388609f, 0.3f, -100f,
    ];

    private const float Alpha = 0.3f;
    private const float Gamma = 1.0507f;

    private static readonly (UnaryKind Kind, Func<float, float> Ref)[] Exact =
    [
        (UnaryKind.Abs, MathF.Abs),
        (UnaryKind.Neg, v => -v),
        (UnaryKind.Square, v => v * v),
        (UnaryKind.Sqrt, MathF.Sqrt),
        (UnaryKind.Recip, v => 1f / v),
        (UnaryKind.Rsqrt, v => 1f / MathF.Sqrt(v)),
        (UnaryKind.Sign, v => v > 0 ? 1f : v < 0 ? -1f : v),
        (UnaryKind.Floor, MathF.Floor),
        (UnaryKind.Ceil, MathF.Ceiling),
        (UnaryKind.Round, v => MathF.Round(v, MidpointRounding.ToEven)),
        (UnaryKind.Softsign, v => v / (1f + MathF.Abs(v))),
        (UnaryKind.LeakyRelu, v => v >= 0 ? v : Alpha * v),
        (UnaryKind.ThresholdedRelu, v => v > Alpha ? v : 0f),
        (UnaryKind.Not, v => v != 0 ? 0f : 1f),
        (UnaryKind.IsNaN, v => float.IsNaN(v) ? 1f : 0f),
        (UnaryKind.IsInf, v => float.IsInfinity(v) ? 1f : 0f),
    ];

    private static readonly (UnaryKind Kind, Func<float, float> Ref)[] EluFamily =
    [
        (UnaryKind.Elu, v => v >= 0 ? v : Alpha * (MathF.Exp(v) - 1f)),
        (UnaryKind.Celu, v => MathF.Max(0f, v) + MathF.Min(0f, Alpha * (MathF.Exp(v / Alpha) - 1f))),
        (UnaryKind.Selu, v => v > 0 ? Gamma * v : Gamma * Alpha * (MathF.Exp(v) - 1f)),
    ];

    private static readonly int[] Lengths = [1, 3, 4, 7, 8, 15, 16, 17, 37, 64, 67];

    public static TheoryData<int, int> Cases() => Grid(Exact.Length);

    public static TheoryData<int, int> EluCases() => Grid(EluFamily.Length);

    private static TheoryData<int, int> Grid(int kinds)
    {
        var d = new TheoryData<int, int>();
        for (int k = 0; k < kinds; k++)
        {
            foreach (int n in Lengths)
            {
                d.Add(k, n);
            }
        }
        return d;
    }

    private static unsafe (float[] X, float[] Y) Run(UnaryKind k, int n, int seed)
    {
        var x = Kit.Rand(n, seed, 10f);
        for (int i = 0; i < n; i += 3)
        {
            x[i] = Specials[(i / 3) % Specials.Length];
        }
        var y = new float[n];
        fixed (float* px = x, py = y)
        {
            ScalarMath.Unary(k, px, py, n, Alpha, Gamma);
        }
        return (x, y);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesScalarBits(int kind, int n)
    {
        var (k, f) = Exact[kind];
        var (x, y) = Run(k, n, 900 + kind);
        for (int i = 0; i < n; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(f(x[i])) == BitConverter.SingleToInt32Bits(y[i]) || (float.IsNaN(f(x[i])) && float.IsNaN(y[i])),
                $"{k}({x[i]}) = {y[i]}, expected {f(x[i])} (tier {CpuIsa.Name(CpuIsa.Level)})");
        }
    }

    [Theory]
    [MemberData(nameof(EluCases))]
    public void EluFamilyMatchesScalar(int kind, int n)
    {
        var (k, f) = EluFamily[kind];
        var (x, y) = Run(k, n, 950 + kind);
        for (int i = 0; i < n; i++)
        {
            float e = f(x[i]);
            bool ok = float.IsNaN(e) ? float.IsNaN(y[i]) : e == y[i] || Math.Abs(e - y[i]) <= 1e-6f + 4e-7f * Math.Abs(e);
            Assert.True(ok, $"{k}({x[i]}) = {y[i]}, expected {e} (tier {CpuIsa.Name(CpuIsa.Level)})");
        }
    }
}
