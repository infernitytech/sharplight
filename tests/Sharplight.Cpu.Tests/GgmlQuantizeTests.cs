namespace Sharplight.Cpu.Tests;

/// <summary>
/// The CPU quantizers against ggml's reference quantizers (quantize_row_*_ref): Fixtures/ggml_quantize_ref.bin holds deterministic
/// inputs (gaussian, uniform, outliers, all-zero blocks, one-sided and constant data) and the exact bytes ggml produced for each
/// format (Fixtures/make_quantize_reference.c). Quantize must match byte for byte and round-trip through the dequantizer.
/// </summary>
public unsafe class GgmlQuantizeTests
{
    private static readonly (int Id, WeightFormat Format, double MaxRelRms)[] s_formats =
    [
        (2, WeightFormat.Q4_0, 0.20), (3, WeightFormat.Q4_1, 0.15), (6, WeightFormat.Q5_0, 0.10), (7, WeightFormat.Q5_1, 0.08),
        (8, WeightFormat.Q8_0, 0.015), (12, WeightFormat.Q4_K, 0.15), (13, WeightFormat.Q5_K, 0.08), (14, WeightFormat.Q6_K, 0.04),
    ];

    private sealed record Case(int Rows, int Cols, float[] Input, byte[][] Expected);

    private static readonly Lazy<List<Case>> s_cases = new(Load);

    private static List<Case> Load()
    {
        using var reader = new BinaryReader(File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Fixtures", "ggml_quantize_ref.bin")));
        int count = reader.ReadInt32();
        var cases = new List<Case>();
        for (int c = 0; c < count; c++)
        {
            int rows = reader.ReadInt32();
            int cols = reader.ReadInt32();
            var input = new float[rows * cols];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = reader.ReadSingle();
            }

            var expected = new byte[s_formats.Length][];
            for (int t = 0; t < s_formats.Length; t++)
            {
                Assert.Equal(s_formats[t].Id, reader.ReadInt32());
                var f = s_formats[t].Format;
                expected[t] = reader.ReadBytes(rows * (cols / Quant.BlockSize(f)) * Quant.BlockBytes(f));
            }

            cases.Add(new Case(rows, cols, input, expected));
        }

        return cases;
    }

    public static IEnumerable<object[]> Combinations()
    {
        int cases = s_cases.Value.Count;
        for (int c = 0; c < cases; c++)
        {
            for (int t = 0; t < s_formats.Length; t++)
            {
                yield return [c, t];
            }
        }
    }

    private static byte[] QuantizeRows(Case c, WeightFormat f)
    {
        int rowBytes = c.Cols / Quant.BlockSize(f) * Quant.BlockBytes(f);
        var output = new byte[c.Rows * rowBytes];
        fixed (float* src = c.Input)
        fixed (byte* dst = output)
        {
            for (int r = 0; r < c.Rows; r++)
            {
                Quant.Quantize(f, src + (long)r * c.Cols, c.Cols, dst + (long)r * rowBytes);
            }
        }

        return output;
    }

    [Theory, MemberData(nameof(Combinations))]
    public void MatchesGgmlBytes(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var f = s_formats[formatIndex].Format;
        Assert.True(Quant.CanQuantize(f));
        var actual = QuantizeRows(c, f);
        var expected = c.Expected[formatIndex];
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] != actual[i])
            {
                int block = i / Quant.BlockBytes(f);
                Assert.Fail($"{f} case {caseIndex}: first difference at byte {i} (block {block}, offset {i % Quant.BlockBytes(f)}): expected 0x{expected[i]:X2}, got 0x{actual[i]:X2}");
            }
        }
    }

    [Theory, MemberData(nameof(Combinations))]
    public void RoundTripsWithinBound(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var (_, f, bound) = s_formats[formatIndex];
        var packed = QuantizeRows(c, f);
        var decoded = new float[c.Input.Length];
        fixed (byte* src = packed)
        fixed (float* dst = decoded)
        {
            Quant.Dequantize(f, src, decoded.Length, dst);
        }

        double err = 0;
        double energy = 0;
        for (int i = 0; i < decoded.Length; i++)
        {
            double d = decoded[i] - c.Input[i];
            err += d * d;
            energy += (double)c.Input[i] * c.Input[i];
        }

        if (energy == 0)
        {
            Assert.Equal(0, err);
            return;
        }

        double rel = Math.Sqrt(err / energy);
        Assert.True(rel <= bound, $"{f} case {caseIndex}: relative RMS error {rel:F4} exceeds {bound}");
    }
}
