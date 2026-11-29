namespace Sharplight.Cpu.Tests;

/// <summary>The RoundNvfp4 op (NVFP4 fake quantization) against torch's reference values and a spec-derived C# reference.</summary>
public class RoundNvfp4Tests
{
    // Rows generated with transformers-style nvfp4_fake_quantize (torch): mixed values, e2m1 ties at scale 1, scale clamped up
    // (amax / 6 < 2^-9), scale clamped down (amax / 6 > 448) and an all-zero group.
    private static readonly float[] s_torchInput =
    [
        0.100000001f, -0.699999988f, 3.29999995f, 7.30000019f, -2.20000005f, 0.0f, 1.89999998f, -5.5f, 4.4000001f, 0.620000005f, -0.310000002f, 2.9000001f, -6.0999999f, 0.0500000007f, 1.10000002f, -0.899999976f,
        6.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f, 1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -5.0f, 0.250000089f,
        9.99999975e-05f, -0.000199999995f, 2.99999992e-05f, 0.0f, 0.000500000024f, -0.00100000005f, 0.000699999975f, 9.99999975e-06f, 0.0f, 0.000199999995f, -0.00039999999f, 0.000600000028f, 0.00100000005f, -0.000300000014f, 1.99999995e-05f, 0.000899999985f,
        100000.0f, -50000.0f, 20000.0f, 3000.0f, -1000.0f, 700.0f, -90000.0f, 150000.0f, 0.0f, 10.0f, -30000.0f, 80000.0f, 40000.0f, -60000.0f, 25000.0f, 10000.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    ];

    private static readonly float[] s_torchOutput =
    [
        0.0f, -0.625f, 3.75f, 7.5f, -2.5f, 0.0f, 1.875f, -5.0f, 5.0f, 0.625f, -0.0f, 2.5f, -5.0f, 0.0f, 1.25f, -0.625f,
        6.0f, 0.0f, -0.0f, 1.0f, -1.0f, 1.0f, -1.0f, 2.0f, -2.0f, 2.0f, -2.0f, 4.0f, -4.0f, 4.0f, -4.0f, 0.5f,
        0.0f, -0.0f, 0.0f, 0.0f, 0.0009765625f, -0.0009765625f, 0.0009765625f, 0.0f, 0.0f, 0.0f, -0.0f, 0.0009765625f, 0.0009765625f, -0.0f, 0.0f, 0.0009765625f,
        2688.0f, -2688.0f, 2688.0f, 2688.0f, -896.0f, 672.0f, -2688.0f, 2688.0f, 0.0f, 0.0f, -2688.0f, 2688.0f, 2688.0f, -2688.0f, 2688.0f, 2688.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    ];

    private static float[] Run(float[] input, int rows, int cols)
    {
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, cols);
        tg.B.Output("y", tg.B.RoundNvfp4(x));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: Math.Max(64, rows));
        Kit.Set(m, x, input);
        var p = Kit.P(rows);
        m.Run(p);
        return Kit.Out(m, "y", p);
    }

    private static void AssertBitEqual(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"{what}: element {i}: expected {expected[i]:R}, got {actual[i]:R} (input {i})");
        }
    }

    [Fact]
    public void MatchesTorchValues()
    {
        AssertBitEqual(s_torchOutput, Run(s_torchInput, 5, 16), "op");
        AssertBitEqual(s_torchOutput, Nvfp4Reference.Quantize(s_torchInput), "reference");
        var direct = new float[s_torchInput.Length];
        Nvfp4.RoundGroups(s_torchInput, direct);
        AssertBitEqual(s_torchOutput, direct, "Nvfp4.RoundGroups");
    }

    [Fact]
    public void ReferenceE4m3RoundsToNearestEven()
    {
        Assert.Equal(1f / 512f, Nvfp4Reference.E4m3(1f / 512f));
        Assert.Equal(2f / 512f, Nvfp4Reference.E4m3(1.5f / 512f));    // tie between codes 1 and 2: even code
        Assert.Equal(2f / 512f, Nvfp4Reference.E4m3(2.5f / 512f));    // tie between codes 2 and 3
        Assert.Equal(1f, Nvfp4Reference.E4m3(1.0625f));               // tie between 1 (code 56) and 1.125 (code 57): even
        Assert.Equal(448f, Nvfp4Reference.E4m3(448f));
    }

    [Theory]
    [InlineData(1, 16, 1)]
    [InlineData(7, 48, 2)]
    [InlineData(33, 64, 3)]
    [InlineData(5, 4096, 4)]
    public void MatchesReferenceOnRandomData(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var input = new float[rows * cols];
        for (int g = 0; g < input.Length; g += 16)
        {
            // Each group draws its own magnitude, from far below the smallest scale to beyond the largest one.
            double magnitude = Math.Pow(10, (rng.NextDouble() * 9) - 5);
            int kind = rng.Next(8);
            for (int i = 0; i < 16; i++)
            {
                double v = (rng.NextDouble() * 2) - 1;
                input[g + i] = kind switch
                {
                    0 => 0f,
                    1 => (float)(v * magnitude * 1e-4),
                    2 => (float)(v * magnitude * 1e4),
                    _ => (float)(v * magnitude),
                };
            }
        }

        AssertBitEqual(Nvfp4Reference.Quantize(input), Run(input, rows, cols), $"{rows}x{cols}");
    }

    [Fact]
    public void RoundsEveryTieAndItsNeighboursLikeTheReference()
    {
        // Groups whose amax is 6 * s (s an E4M3 value, so the scale is s) holding the boundaries s * {0.25, 0.75, ..., 5} and the
        // adjacent floats on both sides.
        var values = new List<float>();
        foreach (float s in new[] { 1f / 512f, 3f / 512f, 0.01171875f, 0.5f, 1f, 1.125f, 3f, 7f, 14f, 96f, 448f })
        {
            foreach (float edge in new[] { 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5f })
            {
                float b = edge * s;
                var group = new List<float> { 6f * s, b, -b, MathF.BitIncrement(b), MathF.BitDecrement(b), -MathF.BitIncrement(b), -MathF.BitDecrement(b) };
                while (group.Count < 16)
                {
                    group.Add(group.Count % 2 == 0 ? 0f : edge * s * 0.5f);
                }

                values.AddRange(group);
            }
        }

        var input = values.ToArray();
        AssertBitEqual(Nvfp4Reference.Quantize(input), Run(input, input.Length / 16, 16), "ties");
    }

    [Fact]
    public void KeepsTheShapeOfHigherRankInputs()
    {
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, 2, 32);
        var y = tg.B.RoundNvfp4(x);
        Assert.Equal(x.Shape, y.Shape);
        Assert.Throws<ArgumentException>(() => tg.B.RoundNvfp4(tg.InF("bad", TestGraph.T, 24)));
    }
}
