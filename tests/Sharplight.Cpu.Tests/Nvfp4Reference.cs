namespace Sharplight.Cpu.Tests;

/// <summary>NVFP4 fake quantization written straight from the spec (transformers' <c>nvfp4_fake_quantize</c>), independent of the engine's bit tricks.</summary>
internal static class Nvfp4Reference
{
    /// <summary>The non-negative float8 E4M3FN values, indexed by code (0 .. 126; 127 is NaN).</summary>
    private static readonly double[] s_e4m3 = Enumerable.Range(0, 127)
        .Select(code => code >> 3 == 0 ? (code & 7) * Math.Pow(2, -9) : (1 + ((code & 7) / 8.0)) * Math.Pow(2, (code >> 3) - 7))
        .ToArray();

    /// <summary>Round to nearest even onto E4M3FN of a value in [2^-9, 448].</summary>
    public static float E4m3(float v)
    {
        int best = 0;
        for (int code = 1; code < s_e4m3.Length; code++)
        {
            double d = Math.Abs(s_e4m3[code] - v);
            double db = Math.Abs(s_e4m3[best] - v);
            if (d < db || (d == db && (code & 1) == 0))
            {
                best = code;
            }
        }

        return (float)s_e4m3[best];
    }

    /// <summary>Quantizes <paramref name="x"/> in groups of 16 with the formula of the transformers reference, in f32 arithmetic.</summary>
    public static float[] Quantize(float[] x)
    {
        var y = new float[x.Length];
        for (int g = 0; g < x.Length; g += 16)
        {
            float amax = 0;
            for (int i = 0; i < 16; i++)
            {
                amax = Math.Max(amax, Math.Abs(x[g + i]));
            }

            float scale = E4m3(Math.Clamp(amax / 6f, 1f / 512f, 448f));
            for (int i = 0; i < 16; i++)
            {
                float scaled = x[g + i] / scale;
                float magnitude = Math.Min(Math.Abs(scaled), 6f);
                float step = magnitude < 2 ? 0.5f : magnitude < 4 ? 1f : 2f;
                float rounded = MathF.Round(magnitude / step, MidpointRounding.ToEven) * step;
                y[g + i] = MathF.CopySign(rounded, scaled) * scale;
            }
        }

        return y;
    }
}
