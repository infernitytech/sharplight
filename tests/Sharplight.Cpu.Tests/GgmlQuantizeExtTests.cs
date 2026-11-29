namespace Sharplight.Cpu.Tests;

/// <summary>
/// The CPU quantizers against ggml (Fixtures/ggml_quantize_ext_ref.bin from Fixtures/make_quantize_reference.c --ext): on the inputs
/// of <see cref="GgmlQuantizeTests"/>, the reference quantizers of q2_K, q3_K, iq4_nl and iq4_xs, and for every format that takes
/// importance weights the bytes of ggml's quantize_&lt;type&gt;(row, dst, 1, cols, importance) with one importance vector per case
/// (log-uniform over four orders of magnitude with some tiny columns; all equal in case 1). Quantize must match byte for byte and
/// round-trip through the dequantizer.
/// </summary>
public unsafe class GgmlQuantizeExtTests
{
    private static readonly (int Id, WeightFormat Format, double MaxRelRms)[] s_refFormats =
    [
        (10, WeightFormat.Q2_K, 0.45), (11, WeightFormat.Q3_K, 0.25), (20, WeightFormat.IQ4_NL, 0.15), (23, WeightFormat.IQ4_XS, 0.15),
    ];

    // Importance-weighted error bounds: the weights favour some columns, so the plain RMS error may grow a little over the reference.
    private static readonly (int Id, WeightFormat Format, double MaxRelRms)[] s_importanceFormats =
    [
        (2, WeightFormat.Q4_0, 0.25), (3, WeightFormat.Q4_1, 0.20), (6, WeightFormat.Q5_0, 0.12), (7, WeightFormat.Q5_1, 0.10),
        (10, WeightFormat.Q2_K, 0.55), (11, WeightFormat.Q3_K, 0.30), (12, WeightFormat.Q4_K, 0.20), (13, WeightFormat.Q5_K, 0.10),
        (14, WeightFormat.Q6_K, 0.07), (20, WeightFormat.IQ4_NL, 0.20), (23, WeightFormat.IQ4_XS, 0.20),
    ];

    private sealed record Case(int Rows, int Cols, float[] Input, float[] Importance, byte[][] ExpectedRef, byte[][] ExpectedImportance, byte[] ExpectedFileIq4Nl);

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
        using var reader = new BinaryReader(File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Fixtures", "ggml_quantize_ext_ref.bin")));
        int count = reader.ReadInt32();
        var cases = new List<Case>();
        for (int c = 0; c < count; c++)
        {
            int rows = reader.ReadInt32();
            int cols = reader.ReadInt32();
            var input = ReadFloats(reader, rows * cols);
            var importance = ReadFloats(reader, cols);
            var expectedRef = ReadFormats(reader, s_refFormats, rows, cols);
            var expectedImportance = ReadFormats(reader, s_importanceFormats, rows, cols);
            var expectedFile = ReadFormats(reader, [(20, WeightFormat.IQ4_NL, 0)], rows, cols)[0];
            cases.Add(new Case(rows, cols, input, importance, expectedRef, expectedImportance, expectedFile));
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

    public static IEnumerable<object[]> RefCombinations() => Combinations(s_refFormats.Length);

    public static IEnumerable<object[]> ImportanceCombinations() => Combinations(s_importanceFormats.Length);

    private static byte[] QuantizeRows(Case c, WeightFormat f, bool withImportance)
    {
        int rowBytes = c.Cols / Quant.BlockSize(f) * Quant.BlockBytes(f);
        var output = new byte[c.Rows * rowBytes];
        fixed (float* src = c.Input)
        fixed (float* importance = c.Importance)
        fixed (byte* dst = output)
        {
            for (int r = 0; r < c.Rows; r++)
            {
                Quant.Quantize(f, src + (long)r * c.Cols, c.Cols, dst + (long)r * rowBytes, withImportance ? importance : null);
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

    [Theory, MemberData(nameof(RefCombinations))]
    public void ReferenceMatchesGgmlBytes(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var f = s_refFormats[formatIndex].Format;
        Assert.True(Quant.CanQuantize(f));
        AssertSameBytes(c.ExpectedRef[formatIndex], QuantizeRows(c, f, false), f, caseIndex);
    }

    [Theory, MemberData(nameof(RefCombinations))]
    public void ReferenceRoundTripsWithinBound(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var (_, f, bound) = s_refFormats[formatIndex];
        AssertRoundTrip(c, f, QuantizeRows(c, f, false), bound, caseIndex);
    }

    [Theory, MemberData(nameof(ImportanceCombinations))]
    public void ImportanceMatchesGgmlBytes(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var f = s_importanceFormats[formatIndex].Format;
        Assert.True(Quant.UsesImportance(f));
        AssertSameBytes(c.ExpectedImportance[formatIndex], QuantizeRows(c, f, true), f, caseIndex);
    }

    [Theory, MemberData(nameof(ImportanceCombinations))]
    public void ImportanceRoundTripsWithinBound(int caseIndex, int formatIndex)
    {
        var c = s_cases.Value[caseIndex];
        var (_, f, bound) = s_importanceFormats[formatIndex];
        AssertRoundTrip(c, f, QuantizeRows(c, f, true), bound, caseIndex);
    }

    [Theory, InlineData((int)WeightFormat.Q8_0), InlineData((int)WeightFormat.F8E4M3_B32)]
    public void FormatsWithoutImportanceIgnoreIt(int format)
    {
        var f = (WeightFormat)format;
        var c = s_cases.Value[0];
        Assert.False(Quant.UsesImportance(f));
        Assert.Equal(QuantizeRows(c, f, false), QuantizeRows(c, f, true));
    }

    /// <summary>
    /// <see cref="Quant.QuantizeRow"/> is what llama-quantize runs: ggml's quantize_&lt;type&gt; without weights, which for iq4_nl searches
    /// scales (unlike quantize_row_iq4_nl_ref) and for every other format equals the reference quantizer.
    /// </summary>
    [Theory, MemberData(nameof(CaseIndices))]
    public void RowQuantizerMatchesGgmlWithoutWeights(int caseIndex)
    {
        var c = s_cases.Value[caseIndex];
        int rowBytes = c.Cols / 32 * 18;
        var output = new byte[c.Rows * rowBytes];
        fixed (float* src = c.Input)
        fixed (byte* dst = output)
        {
            for (int r = 0; r < c.Rows; r++)
            {
                Quant.QuantizeRow(WeightFormat.IQ4_NL, src + (long)r * c.Cols, c.Cols, dst + (long)r * rowBytes, null);
            }
        }

        AssertSameBytes(c.ExpectedFileIq4Nl, output, WeightFormat.IQ4_NL, caseIndex);
        for (int t = 0; t < s_refFormats.Length; t++)
        {
            var f = s_refFormats[t].Format;
            if (f == WeightFormat.IQ4_NL)
            {
                continue;
            }

            int bytes = c.Cols / Quant.BlockSize(f) * Quant.BlockBytes(f);
            var row = new byte[c.Rows * bytes];
            fixed (float* src = c.Input)
            fixed (byte* dst = row)
            {
                for (int r = 0; r < c.Rows; r++)
                {
                    Quant.QuantizeRow(f, src + (long)r * c.Cols, c.Cols, dst + (long)r * bytes, null);
                }
            }

            AssertSameBytes(c.ExpectedRef[t], row, f, caseIndex);
        }
    }

    public static IEnumerable<object[]> CaseIndices() => Enumerable.Range(0, s_cases.Value.Count).Select(c => new object[] { c });
}
