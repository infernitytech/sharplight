namespace Sharplight.Cpu.Tests;

/// <summary>
/// The 1-3 bit grid quantizers against ggml (Fixtures/ggml_quantize_iq_ref.bin from Fixtures/make_quantize_reference.c --iq, #308): on
/// the inputs and importance vectors of <see cref="GgmlQuantizeExtTests"/>, the bytes of ggml's quantize_&lt;type&gt;(row, dst, 1, cols,
/// importance) for iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s and iq1_m, and of quantize_&lt;type&gt;(row, dst, 1, cols, NULL) for the
/// four that run without weights (iq2_s, iq3_xxs, iq3_s, iq1_m). <see cref="Quant.QuantizeRow"/> must match byte for byte and round-trip
/// through the dequantizer.
/// </summary>
public unsafe class GgmlQuantizeIqTests
{
    // Relative RMS error bounds of the round trip, a sanity check on top of the byte comparison: ggml's own bytes decode to these
    // errors (1.5-3.4 bit formats; iq2_xxs on the uniform case 2 is at 0.86, iq3_s on case 3 at 0.63 because ggml's
    // quantize_row_iq3_s_impl does not advance its code pointers past an all-zero 32-value block, so the following blocks decode wrong).
    private static readonly (int Id, WeightFormat Format, double MaxRelRms)[] s_importanceFormats =
    [
        (16, WeightFormat.IQ2_XXS, 0.90), (17, WeightFormat.IQ2_XS, 0.70), (22, WeightFormat.IQ2_S, 0.75), (18, WeightFormat.IQ3_XXS, 0.50),
        (21, WeightFormat.IQ3_S, 0.65), (19, WeightFormat.IQ1_S, 0.90), (29, WeightFormat.IQ1_M, 0.85),
    ];

    private static readonly (int Id, WeightFormat Format, double MaxRelRms)[] s_plainFormats =
    [
        (22, WeightFormat.IQ2_S, 0.75), (18, WeightFormat.IQ3_XXS, 0.50), (21, WeightFormat.IQ3_S, 0.65), (29, WeightFormat.IQ1_M, 0.85),
    ];

    // Case 6 (constant blocks, values of 1e-6 and one spike of 100 per 256) is beyond the grids: ggml's bytes miss by 0.6-0.8, iq1_m
    // without weights by 4.4. Its bytes are still compared.
    private const int SpikeCase = 6;

    private sealed record Case(int Rows, int Cols, float[] Input, float[] Importance, byte[][] ExpectedImportance, byte[][] ExpectedPlain);

    private static readonly Lazy<List<Case>> s_cases = new(Load);

    private static byte[][] ReadFormats(BinaryReader reader, (int Id, WeightFormat Format, double MaxRelRms)[] formats, int rows, int cols)
    {
        var expected = new byte[formats.Length][];
        for (int t = 0; t < formats.Length; t++)
        {
            Assert.Equal(formats[t].Id, reader.ReadInt32());
            var f = formats[t].Format;
            expected[t] = reader.ReadBytes(rows * (cols / Quant.BlockSize(f)) * Quant.BlockBytes(f));
        }

        return expected;
    }

    private static float[] ReadFloats(BinaryReader reader, int count)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = reader.ReadSingle();
        }

        return values;
    }

    private static List<Case> Load()
    {
        using var reader = new BinaryReader(File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Fixtures", "ggml_quantize_iq_ref.bin")));
        int count = reader.ReadInt32();
        var cases = new List<Case>();
        for (int c = 0; c < count; c++)
        {
            int rows = reader.ReadInt32();
            int cols = reader.ReadInt32();
            var input = ReadFloats(reader, rows * cols);
            var importance = ReadFloats(reader, cols);
            var withImportance = ReadFormats(reader, s_importanceFormats, rows, cols);
            var plain = ReadFormats(reader, s_plainFormats, rows, cols);
            cases.Add(new Case(rows, cols, input, importance, withImportance, plain));
        }

        return cases;
    }

    private static IEnumerable<object[]> Combinations(int formats)
    {
        int cases = s_cases.Value.Count;
        for (int c = 0; c < cases; c++)
        {
            for (int t = 0; t < formats; t++)
            {
                yield return [c, t];
            }
        }
    }

    public static IEnumerable<object[]> ImportanceCombinations() => Combinations(s_importanceFormats.Length);

    public static IEnumerable<object[]> PlainCombinations() => Combinations(s_plainFormats.Length);

    private static byte[] QuantizeRows(Case c, WeightFormat f, bool withImportance)
    {
        int rowBytes = c.Cols / Quant.BlockSize(f) * Quant.BlockBytes(f);
        var output = new byte[c.Rows * rowBytes];
        output.AsSpan().Fill(0xA5);
        fixed (float* src = c.Input)
        fixed (float* importance = c.Importance)
        fixed (byte* dst = output)
        {
            for (int r = 0; r < c.Rows; r++)
            {
                Quant.QuantizeRow(f, src + (long)r * c.Cols, c.Cols, dst + (long)r * rowBytes, withImportance ? importance : null);
            }
        }

        return output;
    }

    private static void AssertSameBytes(byte[] expected, byte[] actual, WeightFormat f, int caseIndex)
    {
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

    private static void AssertRoundTrip(Case c, WeightFormat f, byte[] packed, double bound, int caseIndex)
    {
        if (caseIndex == SpikeCase)
        {
            return;
        }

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

    [Theory, MemberData(nameof(ImportanceCombinations))]
    public void ImportanceMatchesGgmlBytes(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var f = s_importanceFormats[formatIndex].Format;
        Assert.True(Quant.CanQuantizeRow(f));
        Assert.True(Quant.UsesImportance(f));
        Assert.False(Quant.CanQuantize(f));
        AssertSameBytes(c.ExpectedImportance[formatIndex], QuantizeRows(c, f, true), f, caseIndex);
    }

    [Theory, MemberData(nameof(ImportanceCombinations))]
    public void ImportanceRoundTripsWithinBound(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var (_, f, bound) = s_importanceFormats[formatIndex];
        AssertRoundTrip(c, f, QuantizeRows(c, f, true), bound, caseIndex);
    }

    [Theory, MemberData(nameof(PlainCombinations))]
    public void WithoutWeightsMatchesGgmlBytes(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var f = s_plainFormats[formatIndex].Format;
        Assert.False(Quant.RequiresImportance(f));
        AssertSameBytes(c.ExpectedPlain[formatIndex], QuantizeRows(c, f, false), f, caseIndex);
    }

    [Theory, MemberData(nameof(PlainCombinations))]
    public void WithoutWeightsRoundTripsWithinBound(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var (_, f, bound) = s_plainFormats[formatIndex];
        AssertRoundTrip(c, f, QuantizeRows(c, f, false), bound, caseIndex);
    }

    [Theory, InlineData((int)WeightFormat.IQ2_XXS), InlineData((int)WeightFormat.IQ2_XS), InlineData((int)WeightFormat.IQ1_S)]
    public void FormatsThatNeedWeightsRefuseToRunWithout(int format)
    {
        var f = (WeightFormat)format;
        var c = s_cases.Value[0];
        Assert.True(Quant.RequiresImportance(f));
        Assert.Throws<ArgumentException>(() => QuantizeRows(c, f, false));
    }
}
