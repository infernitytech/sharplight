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
}
