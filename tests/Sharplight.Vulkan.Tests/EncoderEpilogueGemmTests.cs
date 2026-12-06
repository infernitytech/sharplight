using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// An f16 ONNX encoder's MLP block (#1691): static [B, T, K] activations, f16 weights, the up projection's bias and erf GELU and the down
/// projection's bias and residual folded into the products (the hand-written f16 GEMM's <c>H_EPI1</c> store on CUDA after the leading axes
/// become one row axis, the split-K reduction on Vulkan), checked against the CPU. The GELU is written out with the f16-rounded √2 of
/// fp16 exports (1.4140625), as ViT-B/16's model_fp16.onnx has it.
/// </summary>
public sealed class EncoderEpilogueGemmTests
{
    [Theory]
    [InlineData(4, 100)]
    [InlineData(8, 197)]
    [InlineData(1, 50)]
    public void MlpBlockMatchesCpu(int batch, int tokens)
    {
        Gpu.Require();
        const int Hidden = 256;
        const int Inner = 1024;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", batch, tokens, Hidden);
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11, 0.5f), Inner), b.MatMul(x, tg.RandW("w1", DataType.F16, 0.06f, Inner, Hidden)));
        var erf = b.Unary("Erf", b.Binary("Div", up, tg.Const("sqrt2", [1.4140625f], 1)));
        var gelu = b.Mul(b.Mul(up, b.Add(erf, tg.Const("one", [1f], 1))), tg.Const("half", [0.5f], 1));
        var down = b.Add(tg.Const("b2", Rnd.F(Hidden, 12, 0.5f), Hidden), b.MatMul(gelu, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner)));
        b.Output("y", b.Add(down, x));
        var graph = b.Build();
        var steps = new List<Step> { new(1, 0, (x, Rnd.F((long)batch * tokens * Hidden, 5))) };

        var got = Diff.RunVulkan(graph, steps);
        var want = Diff.RunCpu(graph, steps);

        AssertClose(got[0], want[0], "");
    }

    /// <summary>
    /// #1717: the same block with a dynamic batch ([N, T, K], symbolic N): the leading axis becomes the symbolic row count T·N, and one
    /// compile serves each batch on the launches its rows select (gemm_cm2 + the groups' launches at 100 / 197 rows, the hand-written
    /// GEMM with the groups in its store from 1,024 rows on CUDA).
    /// </summary>
    [Theory]
    [InlineData(197)]
    [InlineData(100)]
    public void DynamicBatchMlpBlockMatchesCpu(int tokens)
    {
        Gpu.Require();
        const int Hidden = 256;
        const int Inner = 1024;
        const int MaxBatch = 16;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", Dim.Sym("T"), tokens, Hidden);
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11, 0.5f), Inner), b.MatMul(x, tg.RandW("w1", DataType.F16, 0.06f, Inner, Hidden)));
        var gelu = b.Unary("Gelu", up);
        var down = b.Add(tg.Const("b2", Rnd.F(Hidden, 12, 0.5f), Hidden), b.MatMul(gelu, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner)));
        b.Output("y", b.Add(down, x));
        var graph = b.Build();
        int[] batches = [1, 8, MaxBatch, 3];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * tokens * Hidden, 5 + i)))).ToList();

        var got = Diff.RunVulkan(graph, steps, maxTokens: MaxBatch);
        var want = Diff.RunCpu(graph, steps, maxTokens: MaxBatch);

        for (int s = 0; s < steps.Count; s++)
        {
            AssertClose(got[s], want[s], $"batch {batches[s]}: ");
        }
    }

    /// <summary>
    /// #1707: rows beyond f16's range (every fifth row scaled by 10^5) go through the row-ranged f16 copy (X_RS), whose scaled rows the
    /// unsplit gemm_cm2 must undo in its store before the bias and GELU (no f16_range_unscale launch follows it then); checked per row.
    /// </summary>
    [Theory]
    [InlineData(4, 100)]
    [InlineData(8, 197)]
    public void RangedRowsMlpBlockMatchesCpu(int batch, int tokens)
    {
        Gpu.Require();
        const int Hidden = 256;
        const int Inner = 1024;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", batch, tokens, Hidden);
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11, 0.5f), Inner), b.MatMul(x, tg.RandW("w1", DataType.F16, 0.06f, Inner, Hidden)));
        var gelu = b.Unary("Gelu", up);
        var down = b.Add(tg.Const("b2", Rnd.F(Hidden, 12, 0.5f), Hidden), b.MatMul(gelu, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner)));
        b.Output("y", b.Add(down, x));
        var graph = b.Build();
        var input = Rnd.F((long)batch * tokens * Hidden, 5);
        for (int row = 0; row < batch * tokens; row += 5)
        {
            for (int k = 0; k < Hidden; k++)
            {
                input[row * Hidden + k] *= 1e5f;
            }
        }

        var steps = new List<Step> { new(1, 0, (x, input)) };

        var got = Diff.RunVulkan(graph, steps)[0];
        var want = Diff.RunCpu(graph, steps)[0];

        Assert.Equal(want.Length, got.Length);
        for (int row = 0; row < batch * tokens; row++)
        {
            var w = want.AsSpan(row * Hidden, Hidden);
            double scale = 0;
            foreach (float v in w)
            {
                scale = Math.Max(scale, Math.Abs((double)v));
            }

            for (int i = 0; i < Hidden; i++)
            {
                float g = got[row * Hidden + i];
                Assert.True(Math.Abs(g - w[i]) <= 0.01 * scale, $"row {row} [{i}] {g} vs {w[i]} (largest of the row {scale})");
            }
        }
    }

    /// <summary>
    /// #1708: a pre-norm encoder layer under fast matrix precision (f16 activation copies): the LayerNorms write the row-ranged f16 copies
    /// their q / k / v-like and up products read (no <c>to_f16_ranged</c> launch runs for them; from the step at which every reader takes the
    /// copy without their f32 rows), and the up projection's store may write the down projection's f16 input. With <paramref name="large"/>
    /// one LayerNorm weight is 4·10^4, so every row of the norms' outputs reaches 2^15 and goes through the copy's range scales; checked per
    /// row (the store's range flags and fixup: <see cref="RangedRowsMlpBlockMatchesCpu"/>).
    /// </summary>
    [Theory]
    [InlineData(8, 197, false)]
    [InlineData(8, 197, true)]
    [InlineData(1, 50, true)]
    public void PreNormLayerMatchesCpu(int batch, int tokens, bool large)
    {
        Gpu.Require();
        // Rows of 512 values or more: the workgroup LayerNorm (layernorm_wg) writes the copy.
        const int Hidden = 512;
        const int Inner = 2048;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", batch, tokens, Hidden);
        var lnWeight = Rnd.F(Hidden, 21, 1f);
        if (large)
        {
            lnWeight[3] = 4e4f;
        }

        var ln1 = b.Emit1("LayerNorm", [x, tg.Const("ln1w", lnWeight, Hidden), tg.Const("ln1b", Rnd.F(Hidden, 22, 0.2f), Hidden)], Attributes.From(("eps", 1e-6f)));
        var qkv = b.Add(tg.Const("bq", Rnd.F(3 * Hidden, 23, 0.5f), 3 * Hidden), b.MatMul(ln1, tg.RandW("wq", DataType.F16, 0.06f, 3 * Hidden, Hidden)));
        var ln2 = b.Emit1("LayerNorm", [x, tg.Const("ln2w", lnWeight, Hidden), tg.Const("ln2b", Rnd.F(Hidden, 24, 0.2f), Hidden)], Attributes.From(("eps", 1e-6f)));
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11, 0.5f), Inner), b.MatMul(ln2, tg.RandW("w1", DataType.F16, 0.06f, Inner, Hidden)));
        var gelu = b.Unary("Gelu", up);
        var down = b.Add(tg.Const("b2", Rnd.F(Hidden, 12, 0.5f), Hidden), b.MatMul(gelu, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner)));
        b.Output("qkv", qkv);
        b.Output("y", b.Add(down, x));
        var graph = b.Build();
        var steps = new List<Step> { new(1, 0, (x, Rnd.F((long)batch * tokens * Hidden, 5))) };
        ICompiledSegment? segment = null;

        var got = Diff.RunVulkan(graph, steps, precision: MatrixPrecision.Fast, inspect: m =>
        {
            segment = m.Segments[0];
            ConvChannelsLastTests.SetProfile(segment);
        })[0];
        var want = Diff.RunCpu(graph, steps)[0];

        // Every f32 output of the step concatenated: q / k / v rows, then y's.
        long rows = (long)batch * tokens;
        Assert.Equal(want.Length, got.Length);
        AssertRowsClose(got.AsSpan(0, (int)(rows * 3 * Hidden)), want.AsSpan(0, (int)(rows * 3 * Hidden)), 3 * Hidden, "qkv ");
        AssertRowsClose(got.AsSpan((int)(rows * 3 * Hidden)), want.AsSpan((int)(rows * 3 * Hidden)), Hidden, "y ");
        if (segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            string all = string.Join("; ", names);
            Assert.False(names.Any(n => n.Contains($"[{Hidden}→{3 * Hidden}]", StringComparison.Ordinal) && n.Contains("x→", StringComparison.Ordinal)), all);
            Assert.False(names.Any(n => n.Contains($"[{Hidden}→{Inner}]", StringComparison.Ordinal) && n.Contains("x→", StringComparison.Ordinal)), all);
            Assert.True(names.Count(n => n.StartsWith("layernorm", StringComparison.Ordinal)) >= 1, all);
        }
    }

    /// <summary>
    /// #1757: the dynamic-batch MLP block under fast matrix precision (f16 activation copies). On Apple GPUs with tensor operations the
    /// f16 products run on gemm_sg, whose unsplit store applies the bias + GELU (writing the down projection's f16 input) and the bias +
    /// residual, and whose split-K reduction applies them at the batches that split K (one image of 197 rows). With <paramref name="ranged"/>
    /// every fifth row is scaled by 10^5: the stores undo the row-ranged copy's scales before the groups, and the GELU rows reaching 2^15
    /// go through the copy's range flags and fixup. Checked per row.
    /// </summary>
    [Theory]
    [InlineData(197, false)]
    [InlineData(197, true)]
    [InlineData(100, true)]
    public void FastPrecisionMlpBlockMatchesCpu(int tokens, bool ranged)
    {
        Gpu.Require();
        const int Hidden = 256;
        const int Inner = 1024;
        const int MaxBatch = 16;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", Dim.Sym("T"), tokens, Hidden);
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11, 0.5f), Inner), b.MatMul(x, tg.RandW("w1", DataType.F16, 0.06f, Inner, Hidden)));
        var gelu = b.Unary("Gelu", up);
        var down = b.Add(tg.Const("b2", Rnd.F(Hidden, 12, 0.5f), Hidden), b.MatMul(gelu, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner)));
        b.Output("y", b.Add(down, x));
        var graph = b.Build();
        int[] batches = [1, 8, MaxBatch, 3];
        var steps = batches.Select((n, i) =>
        {
            var input = Rnd.F((long)n * tokens * Hidden, 5 + i);
            for (int row = 0; ranged && row < n * tokens; row += 5)
            {
                for (int k = 0; k < Hidden; k++)
                {
                    input[row * Hidden + k] *= 1e5f;
                }
            }

            return new Step(n, 0, (x, input));
        }).ToList();

        var got = Diff.RunVulkan(graph, steps, maxTokens: MaxBatch, precision: MatrixPrecision.Fast);
        var want = Diff.RunCpu(graph, steps, maxTokens: MaxBatch);

        for (int s = 0; s < steps.Count; s++)
        {
            AssertRowsClose(got[s], want[s], Hidden, $"batch {batches[s]}: ");
        }
    }

    /// <summary>Each row of <paramref name="got"/> within 1 % of its largest reference value.</summary>
    private static void AssertRowsClose(ReadOnlySpan<float> got, ReadOnlySpan<float> want, int width, string what)
    {
        Assert.Equal(want.Length, got.Length);
        for (int row = 0; row < want.Length / width; row++)
        {
            var w = want.Slice(row * width, width);
            double scale = 0;
            foreach (float v in w)
            {
                scale = Math.Max(scale, Math.Abs((double)v));
            }

            for (int i = 0; i < width; i++)
            {
                float g = got[row * width + i];
                Assert.True(Math.Abs(g - w[i]) <= 0.01 * scale, $"{what}row {row} [{i}] {g} vs {w[i]} (largest of the row {scale})");
            }
        }
    }

    private static void AssertClose(float[] got, float[] want, string what)
    {
        Assert.Equal(want.Length, got.Length);
        double scale = want.Max(v => Math.Abs((double)v));
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(Math.Abs(got[i] - want[i]) <= 0.01 * scale, $"{what}[{i}] {got[i]} vs {want[i]} (largest output {scale})");
        }
    }
}
