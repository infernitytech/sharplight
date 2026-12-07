using System.Runtime.Intrinsics;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="Vec128.FusedMultiplyAddViaDouble"/> (the WebAssembly form of <see cref="Vec128.FusedMultiplyAdd"/>, #2124; here through its
/// generic <see cref="Vector128"/> branch) gives <see cref="MathF.FusedMultiplyAdd"/>'s bits: random lanes, products that cancel the
/// addend, sums landing exactly halfway between two floats after the double rounding, subnormal results, zeros and infinities.
/// </summary>
public class Vec128FmaTests
{
    [Fact]
    public void ViaDoubleIsCorrectlyRounded()
    {
        var rng = new Random(2124);
        var a = new float[4];
        var b = new float[4];
        var c = new float[4];
        for (int n = 0; n < 200_000; n++)
        {
            for (int i = 0; i < 4; i++)
            {
                (a[i], b[i], c[i]) = Case(rng, n % 6);
            }

            var actual = Vec128.FusedMultiplyAddViaDouble(Vector128.Create(a), Vector128.Create(b), Vector128.Create(c));
            for (int i = 0; i < 4; i++)
            {
                float expected = MathF.FusedMultiplyAdd(a[i], b[i], c[i]);
                Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual[i]),
                    $"fma({a[i]:R}, {b[i]:R}, {c[i]:R}) = {expected:R}, got {actual[i]:R}");
            }
        }
    }

    private static (float A, float B, float C) Case(Random rng, int kind)
    {
        switch (kind)
        {
            case 0:
                return (Wide(rng), Wide(rng), Wide(rng));
            case 1:
            {
                // An int32 sum times a scale plus an accumulator, as the fused dots.
                float a = rng.Next(-200_000, 200_000);
                float b = (float)(rng.NextDouble() * 1e-3);
                return (a, b, a * b * (float)(rng.NextDouble() * 2 - 1));
            }

            case 2:
            {
                // c cancels most of a * b.
                float a = Wide(rng);
                float b = Wide(rng);
                return (a, b, -(a * b));
            }

            case 3:
            {
                // a * b has 48 significant bits; c = a float midpoint of it minus a tiny remainder makes double-rounding traps.
                float a = 1f + (rng.Next(1 << 23) / (float)(1 << 23));
                float b = 1f + (rng.Next(1 << 23) / (float)(1 << 23));
                double exact = (double)a * b;
                double ulp = Math.ScaleB(1.0, Math.ILogB(exact) - 23);
                float c = (float)(Math.Floor(exact / ulp) * ulp - exact + ulp / 2 + Math.ScaleB(ulp, -30 + rng.Next(-3, 3)));
                return (a, b, rng.Next(2) == 0 ? c : -c);
            }

            case 4:
            {
                // Subnormal results.
                float a = MathF.ScaleB(1f + (float)rng.NextDouble(), -70);
                float b = MathF.ScaleB(1f + (float)rng.NextDouble(), -70 + rng.Next(-10, 10));
                float c = MathF.ScaleB((float)(rng.NextDouble() * 2 - 1), -130 + rng.Next(-15, 5));
                return (a, b, c);
            }

            default:
            {
                float[] specials = [0f, -0f, 1f, -1f, float.PositiveInfinity, float.NegativeInfinity, float.MaxValue, float.Epsilon, 1e-38f];
                return (specials[rng.Next(specials.Length)], specials[rng.Next(specials.Length)], specials[rng.Next(specials.Length)]);
            }
        }
    }

    private static float Wide(Random rng) => MathF.ScaleB((float)(rng.NextDouble() * 2 - 1), rng.Next(-40, 40));
}
