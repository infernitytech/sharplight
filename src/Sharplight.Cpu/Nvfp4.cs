using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// NVFP4 fake quantization (<c>RoundNvfp4</c>, see <see cref="Graph.StandardOps.RoundNvfp4"/>): groups of 16 values share an E4M3 scale and are
/// rounded to the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} (ties to even). Bit for bit what transformers' <c>nvfp4_fake_quantize</c> computes.
/// </summary>
internal static class Nvfp4
{
    /// <summary>Values per scale group.</summary>
    public const int GroupSize = 16;

    private const float MinScale = 1f / 512f;
    private const float MaxScale = 448f;

    /// <summary>The group scale e4m3(clamp(amax / 6, 2^-9, 448)) as f32 (round to nearest even, subnormals included).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Scale(float amax)
    {
        float q = amax / 6f;
        if (!(q > MinScale))
        {
            return MinScale;
        }

        if (q >= MaxScale)
        {
            return MaxScale;
        }

        if (q < 0.015625f)
        {
            // Subnormal range: multiples of 2^-9 (a value rounding up to 8 steps is the smallest normal, 2^-6).
            return MathF.Round(q * 512f, MidpointRounding.ToEven) * MinScale;
        }

        uint bits = BitConverter.SingleToUInt32Bits(q);
        bits += 0x7FFFFu + ((bits >> 20) & 1u);
        return Math.Min(BitConverter.UInt32BitsToSingle(bits & ~0xFFFFFu), MaxScale);
    }

    /// <summary>sign(x) · e2m1(|x| / scale) · scale (the quotient is the correctly rounded f32 division, like the reference).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Value(float x, float scale)
    {
        float v = MathF.Abs(x / scale);
        float e = v <= 0.25f ? 0f
            : v < 0.75f ? 0.5f
            : v <= 1.25f ? 1f
            : v < 1.75f ? 1.5f
            : v <= 2.5f ? 2f
            : v < 3.5f ? 3f
            : v <= 5f ? 4f
            : 6f;
        return MathF.CopySign(e, x) * scale;
    }

    /// <summary>Rounds <paramref name="x"/> (a multiple of 16 values) group by group into <paramref name="y"/>.</summary>
    public static void RoundGroups(ReadOnlySpan<float> x, Span<float> y)
    {
        if (x.Length % GroupSize != 0 || y.Length < x.Length)
        {
            throw new ArgumentException("RoundNvfp4 needs a length that is a multiple of 16 and an output at least as long.");
        }

        for (int g = 0; g < x.Length; g += GroupSize)
        {
            var group = x.Slice(g, GroupSize);
            float amax = 0f;
            foreach (float v in group)
            {
                amax = MathF.Max(amax, MathF.Abs(v));
            }

            float scale = Scale(amax);
            for (int i = 0; i < GroupSize; i++)
            {
                y[g + i] = Value(group[i], scale);
            }
        }
    }
}
