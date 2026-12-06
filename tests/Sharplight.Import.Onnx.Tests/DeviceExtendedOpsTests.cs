using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// LinearAttention, DeformConv, Unique and long DFTs compute on the GPU under test, without the CPU fallback, what they compute on the CPU, over a
/// symbolic batch.
/// </summary>
public sealed class DeviceExtendedOpsTests
{
    private const int Batch = 3;

    /// <summary>Gated delta rule with grouped query heads (8 query heads over 4 key/value heads), per-key-dim decay and a past state.</summary>
    private static TestModel GatedDeltaGqa()
        => new TestModel().Opset(27).Input("q", "N", 5, 64).Input("k", "N", 5, 32).Input("v", "N", 5, 32).Input("s", "N", 4, 8, 8)
            .Input("g", "N", 5, 32).Input("b", "N", 5, 4).Output("y", "N", 5, 64).Output("sy", "N", 4, 8, 8)
            .Node("LinearAttention", ["q", "k", "v", "s", "g", "b"], ["y", "sy"], TestModel.Attr("q_num_heads", 8), TestModel.Attr("kv_num_heads", 4));

    private static TestModel Linear()
        => new TestModel().Opset(27).Input("q", "N", 6, 16).Input("k", "N", 6, 16).Input("v", "N", 6, 8).Output("y", "N", 6, 8).Output("sy", "N", 2, 8, 4)
            .Node("LinearAttention", ["q", "k", "v"], ["y", "sy"], TestModel.Attr("q_num_heads", 2), TestModel.Attr("kv_num_heads", 2),
                TestModel.AttrS("update_rule", "linear"));

    /// <summary>
    /// LinearAttention rule <paramref name="rule"/> over <paramref name="tokens"/> tokens with 2 key/value heads of 32 and
    /// <paramref name="qHeads"/> query heads: the chunked delta-rule kernels from 64 tokens. Optional past state, decay per head,
    /// beta (delta rules) per head or shared ([N, T, 1]).
    /// </summary>
    private static TestModel ChunkedDelta(int tokens, string rule, int qHeads, bool state, int betaWidth)
    {
        bool gated = rule.StartsWith("gated", StringComparison.Ordinal);
        bool delta = rule.EndsWith("delta", StringComparison.Ordinal);
        var m = new TestModel().Opset(27).Input("q", "N", tokens, qHeads * 32).Input("k", "N", tokens, 64).Input("v", "N", tokens, 64);
        List<string> inputs = ["q", "k", "v", state ? "s" : ""];
        if (state)
        {
            m = m.Input("s", "N", 2, 32, 32);
        }

        if (gated)
        {
            m = m.Input("g", "N", tokens, 2);
        }

        inputs.Add(gated ? "g" : "");
        if (delta)
        {
            m = m.Input("b", "N", tokens, betaWidth);
            inputs.Add("b");
        }

        return m.Output("y", "N", tokens, qHeads * 32).Output("sy", "N", 2, 32, 32)
            .Node("LinearAttention", [.. inputs], ["y", "sy"], TestModel.Attr("q_num_heads", qHeads), TestModel.Attr("kv_num_heads", 2),
                TestModel.AttrS("update_rule", rule));
    }

    /// <summary>Two groups and two offset groups, stride 2 with padding and dilation, a mask and a bias.</summary>
    private static TestModel DeformConv()
        => new TestModel().Opset(22).Input("x", "N", 4, 7, 6).Input("off", "N", 36, 4, 3).Input("m", "N", 18, 4, 3).Output("y", "N", 6, 4, 3)
            .InitF32("w", [6, 2, 3, 3], Rnd(6 * 2 * 9, 7)).InitF32("bias", [6], Rnd(6, 8))
            .Node("DeformConv", ["x", "w", "off", "bias", "m"], ["y"], TestModel.AttrInts("kernel_shape", 3, 3), TestModel.AttrInts("strides", 2, 2),
                TestModel.AttrInts("pads", 1, 1, 1, 1), TestModel.AttrInts("dilations", 1, 2), TestModel.Attr("group", 2), TestModel.Attr("offset_group", 2));

    private static TestModel Unique(int sorted)
        => new TestModel().Opset(11).Input("x", "N", 7).Output("u", "U").Output("i", "U").Output("inv", "M").Output("c", "U")
            .Node("Unique", ["x"], ["u", "i", "inv", "c"], TestModel.Attr("sorted", sorted));

    /// <summary>A real DFT of <paramref name="length"/> points (too long for the importer's dense basis), onesided.</summary>
    private static TestModel LongDft(int length)
        => new TestModel().Opset(20).Input("x", "N", length, 1).Output("y", "N", (length / 2) + 1, 2).InitI64("len", [], length).InitI64("axis", [], 1)
            .Node("DFT", ["x", "len", "axis"], ["y"], TestModel.Attr("onesided", 1));

    /// <summary>
    /// A DFT of <paramref name="length"/> points over <paramref name="inLength"/> input terms (zero-padded when shorter) with
    /// <paramref name="components"/> input components, too long for the importer's dense basis: the device's workgroup FFT (#1022).
    /// </summary>
    private static TestModel FftDft(int length, int inLength, int components, bool inverse, bool oneSided)
    {
        int outBins = inverse && oneSided ? length : oneSided ? (length / 2) + 1 : length;
        int outComponents = inverse && oneSided ? 1 : 2;
        return new TestModel().Opset(20).Input("x", "N", inLength, components).Output("y", "N", outBins, outComponents)
            .InitI64("len", [], length).InitI64("axis", [], 1)
            .Node("DFT", ["x", "len", "axis"], ["y"], TestModel.Attr("onesided", oneSided ? 1 : 0), TestModel.Attr("inverse", inverse ? 1 : 0));
    }

    [Fact]
    public void GatedDeltaRuleWithGroupedHeads_MatchesCpu()
    {
        var beta = Rnd(Batch * 5 * 4, 6).Select(v => v + 0.5f).ToArray();
        var decay = Rnd(Batch * 5 * 32, 5).Select(v => v - 0.3f).ToArray();
        Compare(GatedDeltaGqa(), [Rnd(Batch * 5 * 64, 1), Rnd(Batch * 5 * 32, 2), Rnd(Batch * 5 * 32, 3), Rnd(Batch * 4 * 64, 4), decay, beta], 1e-5);
    }

    [Theory]
    [InlineData(64, "gated_delta", 2, true, 2)]
    [InlineData(150, "gated_delta", 2, false, 1)]
    [InlineData(128, "delta", 2, true, 1)]
    [InlineData(100, "delta", 2, false, 2)]
    [InlineData(64, "linear", 2, true, 0)]
    [InlineData(150, "linear", 2, false, 0)]
    [InlineData(128, "gated", 2, true, 0)]
    [InlineData(100, "gated", 2, false, 0)]
    [InlineData(150, "gated_delta", 4, true, 2)]
    [InlineData(100, "delta", 6, false, 1)]
    [InlineData(128, "gated", 4, true, 0)]
    [InlineData(64, "linear", 8, false, 0)]
    public void ChunkedDeltaRule_MatchesCpu(int tokens, string rule, int qHeads, bool state, int betaWidth)
    {
        int rows = Batch * tokens;
        bool gated = rule.StartsWith("gated", StringComparison.Ordinal);
        // Unit-norm-sized keys (|k|^2 * beta below 2 keeps the delta rule stable over long runs, as L2-normalized keys do).
        List<float[]> inputs = [Rnd(rows * qHeads * 32, 1), [.. Rnd(rows * 64, 2).Select(x => x * 0.35f)], Rnd(rows * 64, 3)];
        if (state)
        {
            inputs.Add(Rnd(Batch * 2 * 32 * 32, 4));
        }

        if (gated)
        {
            inputs.Add([.. Rnd(rows * 2, 5).Select(x => x * 0.2f - 0.1f)]);
        }

        if (betaWidth > 0)
        {
            inputs.Add([.. Rnd(rows * betaWidth, 6).Select(x => x + 0.5f)]);
        }

        Compare(ChunkedDelta(tokens, rule, qHeads, state, betaWidth), inputs, 1e-4);
    }

    [Fact]
    public void LinearRule_MatchesCpu() => Compare(Linear(), [Rnd(Batch * 6 * 16, 1), Rnd(Batch * 6 * 16, 2), Rnd(Batch * 6 * 8, 3)], 1e-5);

    [Fact]
    public void DeformConvWithGroupsAndMask_MatchesCpu()
        => Compare(DeformConv(), [Rnd(Batch * 4 * 7 * 6, 1), [.. Rnd(Batch * 36 * 12, 2).Select(v => v * 3f)], Rnd(Batch * 18 * 12, 3)], 1e-5);

    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    public void Unique_MatchesCpu(int sorted)
    {
        // Repeated values (and a NaN pair) across the batch.
        float[] x = [.. Enumerable.Range(0, Batch * 7).Select(i => (float)((i * 5) % 6) - 2f)];
        x[4] = float.NaN;
        x[11] = float.NaN;
        Compare(Unique(sorted), [x], 0);
    }

    /// <summary>
    /// Real DFTs longer than 1024 points: 1500 = 4·3·5³ runs the workgroup FFT where its 24 KiB row fits the workgroup memory (#1172),
    /// 1210 = 2·5·11² (a prime factor above 7) Bluestein over 2430 terms (four-step on 32 KiB devices, one workgroup on NVIDIA's 48 KiB;
    /// #1242), 4096 the four-step FFT (64 · 64) on every device.
    /// </summary>
    [Theory]
    [InlineData(1500)]
    [InlineData(1210)]
    [InlineData(4096)]
    public void LongRealDft_MatchesCpu(int length) => Compare(LongDft(length), [Rnd(Batch * length, 1)], 2e-4);

    /// <summary>
    /// The workgroup FFT (#1022) on every radix (840 = 4·2·3·5·7, 960 = 4³·3·5, 1024 = 4⁵), forward and inverse, complex input zero-padded
    /// to the length, a one-sided forward spectrum and the real output of an inverse one-sided transform (the vocoders' iSTFT). Rows above
    /// 1024 terms where the device's workgroup memory holds them (#1172; 32 KiB on llvmpipe and Metal, 48 KiB on NVIDIA): WavTokenizer's
    /// 1280-point iSTFT (4⁴·5) and 2048 = 4⁵·2 forward and inverse. Longer rows run the four-step FFT through a global scratch row (#1242:
    /// 4096 inverse, complex and one-sided, 6000 = 75 · 80 forward); lengths with a prime factor above 7 run Bluestein's chirp-z over a smooth
    /// size ≥ 2L − 1 (1018 = 2·509 over 2048 terms, 997 prime over 2000, 1210 = 2·5·11² over 2430 = 45 · 54 and 2003 prime over 4032 = 63 · 64 four-step
    /// on 32 KiB devices).
    /// </summary>
    [Theory]
    [InlineData(840, 840, 2, false, false)]
    [InlineData(840, 840, 2, true, false)]
    [InlineData(960, 600, 2, false, false)]
    [InlineData(1024, 1024, 1, false, true)]
    [InlineData(1024, 513, 2, true, true)]
    [InlineData(1280, 641, 2, true, true)]
    [InlineData(2048, 2048, 2, false, false)]
    [InlineData(2048, 1025, 2, true, true)]
    [InlineData(4096, 4000, 2, true, false)]
    [InlineData(4096, 2049, 2, true, true)]
    [InlineData(6000, 6000, 2, false, false)]
    [InlineData(1018, 1018, 2, false, false)]
    [InlineData(1210, 606, 2, true, true)]
    [InlineData(997, 997, 2, true, false)]
    [InlineData(2003, 1500, 1, false, true)]
    public void FftDft_MatchesCpu(int length, int inLength, int components, bool inverse, bool oneSided)
        => Compare(FftDft(length, inLength, components, inverse, oneSided), [Rnd(Batch * inLength * components, 1)], 1e-5);

    private static void Compare(TestModel model, List<float[]> inputs, double tolerance)
    {
        var gpu = Providers.Get("gpu");
        string path = Path.Combine(Path.GetTempPath(), $"sl-device-extended-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, model.ToBytes());
        try
        {
            var expected = OnnxExec.Run(path, new OnnxImportOptions(), Providers.Cpu, Batch, inputs).Outputs;
            var actual = OnnxExec.Run(path, new OnnxImportOptions(), gpu, Batch, inputs, fallback: false).Outputs;
            Assert.Equal(expected.Length, actual.Length);
            for (int o = 0; o < expected.Length; o++)
            {
                Assert.Equal(expected[o].Length, actual[o].Length);
                double scale = 1 + expected[o].Where(float.IsFinite).Select(v => Math.Abs((double)v)).DefaultIfEmpty(0).Max();
                for (int i = 0; i < expected[o].Length; i++)
                {
                    bool same = float.IsNaN(expected[o][i]) ? float.IsNaN(actual[o][i]) : Math.Abs(actual[o][i] - expected[o][i]) <= tolerance * scale;
                    Assert.True(same, $"output {o} [{i}] gpu {actual[o][i]} vs cpu {expected[o][i]}");
                }
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static float[] Rnd(int n, int seed)
    {
        var r = new Random(seed);
        return [.. Enumerable.Range(0, n).Select(_ => (float)(r.NextDouble() * 2 - 1) * 0.5f)];
    }
}
