namespace Sharplight.Cpu.Tests;

/// <summary>
/// SiLU gives every value the same bits whichever range it is computed in (<see cref="UnaryVectorLoops.Silu"/> runs the tail of a range
/// through the vector arithmetic too): the MoE gated activation (<see cref="MatMulIdOp"/>) applies it to column ranges whose widths
/// follow the thread count and must equal the separate SiLU op bit for bit (#294: <c>MoeTests.GatedPairMatchesSeparateActivation</c>
/// failed by an ulp on the Arm64 runner, where the scalar tail's <c>MathF.Exp</c> differs from the NEON lanes). Run under
/// <c>SHARPLIGHT_CPU_ISA=v128</c> and <c>scalar</c> as well.
/// </summary>
public unsafe class SiluRangeInvarianceTests
{
    [Fact]
    public void SubRangesMatchTheWholeRow()
    {
        const int n = 67;
        var rng = new Random(294);
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = (float)((rng.NextDouble() * 60) - 40);
        }

        x[5] = -16.1f;
        x[6] = -90f;
        x[7] = 88f;
        var whole = new float[n];
        var part = new float[n];
        fixed (float* px = x, pw = whole, pp = part)
        {
            ScalarMath.Unary(UnaryKind.Silu, px, pw, n, 1, 0);
            for (int start = 0; start < 9; start++)
            {
                for (int count = 1; start + count <= n; count++)
                {
                    ScalarMath.Unary(UnaryKind.Silu, px + start, pp + start, count, 1, 0);
                    for (int i = start; i < start + count; i++)
                    {
                        Assert.True(BitConverter.SingleToInt32Bits(whole[i]) == BitConverter.SingleToInt32Bits(part[i]),
                            $"x[{i}] = {x[i]} in [{start}, {start + count}): {part[i]} vs {whole[i]}");
                    }
                }
            }
        }
    }

    /// <summary>
    /// The vector SiLU (e^-|x| form, #376) stays within a few ulp of the exact value above -80 (below, where e^x leaves the normal range, it only stays tiny), keeps the
    /// edge cases (large |x|, ±0, ±∞, NaN) and agrees with <c>MathF</c>'s x / (1 + e^-x) to the same tolerance.
    /// </summary>
    [Fact]
    public void MatchesTheExactValue()
    {
        var values = new List<float>();
        for (float v = -100f; v <= 100f; v += 0.0137f)
        {
            values.Add(v);
        }

        var rng = new Random(376);
        for (int i = 0; i < 20000; i++)
        {
            values.Add((float)((rng.NextDouble() * 40) - 20));
        }

        values.AddRange([0f, -0f, 1e-30f, -1e-30f, 87f, -87f, -87.5f, -88.5f, -103f, 1e6f, -1e6f, float.MaxValue, float.MinValue]);
        var x = values.ToArray();
        var y = new float[x.Length];
        fixed (float* px = x, py = y)
        {
            ScalarMath.Unary(UnaryKind.Silu, px, py, x.Length, 1, 0);
        }

        double worst = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double exact = x[i] / (1 + Math.Exp(-(double)x[i]));
            float mathF = x[i] / (1f + MathF.Exp(-x[i]));
            if (x[i] < -80f)
            {
                // e^x of these is near or below the smallest normal float: every form flushes somewhere in here.
                Assert.True(Math.Abs(y[i]) < 1e-32f, $"silu({x[i]}) = {y[i]}, exact {exact}");
                continue;
            }

            if (exact == 0)
            {
                Assert.Equal(0f, y[i]);
                continue;
            }

            double relative = Math.Abs(y[i] - exact) / Math.Abs(exact);
            worst = Math.Max(worst, relative);
            Assert.True(relative < 1e-6, $"silu({x[i]}) = {y[i]}, exact {exact} (relative {relative:E2})");
            Assert.True(Math.Abs(y[i] - mathF) <= 1e-6 * Math.Abs(exact) + 1e-38, $"silu({x[i]}) = {y[i]}, MathF {mathF}");
        }

        float[] edges = [float.PositiveInfinity, float.NegativeInfinity, float.NaN, -0f];
        var edgeOut = new float[edges.Length];
        fixed (float* px = edges, py = edgeOut)
        {
            ScalarMath.Unary(UnaryKind.Silu, px, py, edges.Length, 1, 0);
        }

        Assert.Equal(float.PositiveInfinity, edgeOut[0]);
        Assert.True(float.IsNaN(edgeOut[1]));
        Assert.True(float.IsNaN(edgeOut[2]));
        Assert.Equal(BitConverter.SingleToInt32Bits(-0f), BitConverter.SingleToInt32Bits(edgeOut[3]));
        Assert.True(worst < 1e-6, $"worst relative error {worst:E2}");
    }
}
