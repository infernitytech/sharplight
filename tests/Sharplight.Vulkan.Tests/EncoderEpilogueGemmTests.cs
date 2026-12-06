using Sharplight.Cuda;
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
    [InlineData(1, 197, false)]
    [InlineData(1, 197, true)]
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
            // The up projection's store, or at one image of 197 rows its split-K reduction (#1748), writes the down projection's f16 input.
            if (rows >= 197)
            {
                Assert.False(names.Any(n => n.Contains($"[{Inner}→{Hidden}]", StringComparison.Ordinal) && n.Contains("x→", StringComparison.Ordinal)), all);
            }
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

    /// <summary>
    /// #1797: a ViT-like attention block under fast matrix precision with f16 weights, for a dynamic batch of images of
    /// <paramref name="tokens"/> rows: x → q / k / v
    /// [768 → 2304] + bias → 12 heads of 64, batched attention per image → o [768 → 768] + bias + x. On Apple GPUs with tensor operations the
    /// q / k / v gemm_sg store (and its split-K reduction where it splits K: images of 50 rows) writes attention's f16 K / V rows, which fa reads in place (no dense
    /// K / V copies), and fa (#1813: one key range on the M6's 12 cores; with key ranges their combine, #1797) writes the o projection's
    /// row-ranged f16 input (no <c>x→ranged f16</c> launch). With <paramref name="ranged"/> the V bias is 4·10^4, so every attention output row
    /// reaches 2^15 and goes through the range flags and fixup. Checked per row against the CPU.
    /// </summary>
    [Theory]
    [InlineData(197, false)]
    [InlineData(197, true)]
    [InlineData(50, true)]
    public void FastPrecisionAttentionBlockMatchesCpu(int tokens, bool ranged)
    {
        Gpu.Require();
        const int Heads = 12;
        const int HeadSize = 64;
        const int Hidden = Heads * HeadSize;
        const int MaxBatch = 8;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T * tokens, Hidden);
        var qkvBias = Rnd.F(3 * Hidden, 31, 0.5f);
        for (int i = 2 * Hidden; ranged && i < 3 * Hidden; i++)
        {
            qkvBias[i] += 4e4f;
        }

        var qkv = b.Add(b.MatMul(x, tg.RandW("wqkv", DataType.F16, 0.05f, 3 * Hidden, Hidden)), tg.Const("bqkv", qkvBias, 3 * Hidden));
        Value Part(int i) => b.Reshape(b.Slice(qkv, -1, i * Hidden, Hidden), 0, Heads, HeadSize);
        var attention = b.Emit1("Attention", [Part(0), Part(1), Part(2)], Attributes.From(("scale", 1f / MathF.Sqrt(HeadSize)),
            (BatchedAttention.RowsAttribute, (long)tokens), (BatchedAttention.KeysAttribute, (long)tokens)));
        var o = b.Add(b.MatMul(b.Reshape(attention, 0, Hidden), tg.RandW("wo", DataType.F16, 0.03f, Hidden, Hidden)), tg.Const("bo", Rnd.F(Hidden, 32, 0.5f), Hidden));
        b.Output("y", b.Add(o, x));
        var graph = b.Build();
        int[] batches = [1, MaxBatch, 3];
        var steps = batches.Select((n, i) => new Step(n, 0, (x, Rnd.F((long)n * tokens * Hidden, 40 + i)))).ToList();
        IProfiledSegment? segment = null;
        var got = Diff.RunVulkan(graph, steps, maxTokens: MaxBatch, precision: MatrixPrecision.Fast, inspect: m =>
        {
            segment = m.Segments[0] as IProfiledSegment;
            segment?.Profile = true;
        });
        var want = Diff.RunCpu(graph, steps, maxTokens: MaxBatch);
        for (int s = 0; s < steps.Count; s++)
        {
            AssertRowsClose(got[s], want[s], Hidden, $"batch {batches[s]}: ");
        }

        // The launches of Metal's tensor-operation form (the profile's launch kinds of every step).
        if (Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixTensorOps) && segment is not null)
        {
            var names = segment.ProfileData.Keys;
            string all = string.Join("; ", names);
            Assert.True(names.Any(n => n.Contains("→f16 k/v", StringComparison.Ordinal)), all);
            Assert.True(tokens >= 197 || names.Any(n => n.Contains("split-k reduce", StringComparison.Ordinal) && n.Contains("→f16 k/v", StringComparison.Ordinal)), all);
            Assert.False(names.Any(n => n.Contains("attn-k", StringComparison.Ordinal) || n.Contains("attn-v", StringComparison.Ordinal)), all);
            // fa in one key range (or the combine of key ranges) writes the copy, so the o projection converts nothing.
            Assert.True(names.Any(n => n.StartsWith("attention", StringComparison.Ordinal)
                && (n.Contains("→ranged f16", StringComparison.Ordinal) || n.Contains("combine f16 copy", StringComparison.Ordinal))), all);
            Assert.False(names.Any(n => n.Contains($"[{Hidden}→{Hidden}]", StringComparison.Ordinal) && n.Contains("x→", StringComparison.Ordinal)), all);
        }
    }

    /// <summary>
    /// #1748: the attention block of <see cref="FastPrecisionAttentionBlockMatchesCpu"/> with a fixed batch (static rows, as OnnxBench's
    /// <c>"fixbatch"</c> encoders): on CUDA and NVIDIA Vulkan <c>fe</c>'s epilogue writes the o projection's plain f16 input (<c>O_H16</c>; no
    /// <c>x→ranged f16</c> launch). With <paramref name="ranged"/> the V bias is 4·10^4: every output value lies between 2^15 and f16's
    /// largest value, which the plain copy holds unscaled. Checked per row against the CPU.
    /// </summary>
    [Theory]
    [InlineData(1, 197, false)]
    [InlineData(4, 197, true)]
    [InlineData(2, 100, false)]
    public void FixedBatchAttentionBlockMatchesCpu(int batch, int tokens, bool ranged)
    {
        Gpu.Require();
        const int Heads = 12;
        const int HeadSize = 64;
        const int Hidden = Heads * HeadSize;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", batch * tokens, Hidden);
        var qkvBias = Rnd.F(3 * Hidden, 31, 0.5f);
        for (int i = 2 * Hidden; ranged && i < 3 * Hidden; i++)
        {
            qkvBias[i] += 4e4f;
        }

        var qkv = b.Add(b.MatMul(x, tg.RandW("wqkv", DataType.F16, 0.05f, 3 * Hidden, Hidden)), tg.Const("bqkv", qkvBias, 3 * Hidden));
        Value Part(int i) => b.Reshape(b.Slice(qkv, -1, i * Hidden, Hidden), 0, Heads, HeadSize);
        var attention = b.Emit1("Attention", [Part(0), Part(1), Part(2)], Attributes.From(("scale", 1f / MathF.Sqrt(HeadSize)),
            (BatchedAttention.RowsAttribute, (long)tokens), (BatchedAttention.KeysAttribute, (long)tokens)));
        var o = b.Add(b.MatMul(b.Reshape(attention, 0, Hidden), tg.RandW("wo", DataType.F16, 0.03f, Hidden, Hidden)), tg.Const("bo", Rnd.F(Hidden, 32, 0.5f), Hidden));
        b.Output("y", b.Add(o, x));
        var graph = b.Build();
        var steps = new List<Step> { new(1, 0, (x, Rnd.F((long)batch * tokens * Hidden, 40))) };
        ICompiledSegment? segment = null;
        var got = Diff.RunVulkan(graph, steps, precision: MatrixPrecision.Fast, inspect: m =>
        {
            segment = m.Segments[0];
            ConvChannelsLastTests.SetProfile(segment);
        })[0];
        var want = Diff.RunCpu(graph, steps)[0];
        AssertRowsClose(got, want, Hidden, "");

        // Where fe runs the register softmax: CUDA, and Vulkan devices whose fragment layout is known.
        bool registerSoftmax = segment is CudaSegment || Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixMmaLayout);
        if (registerSoftmax && segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            string all = string.Join("; ", names);
            Assert.True(names.Any(n => n.StartsWith("attention", StringComparison.Ordinal) && n.Contains("→f16", StringComparison.Ordinal)), all);
            Assert.False(names.Any(n => n.Contains($"[{Hidden}→{Hidden}]", StringComparison.Ordinal) && n.Contains("x→", StringComparison.Ordinal)), all);
        }
    }

    /// <summary>
    /// #1917: DeBERTa-v3-large's MLP widths (1024 → 4096 → 1024) under fast matrix precision at a dynamic row count. At 12 rows the up
    /// projection runs on the skinny GEMM with the bias + GELU in its store, which writes no f16 copy of the group's output: the down
    /// projection must convert its input there (#1748's split-K reduction copy had registered the copy as written at every split row
    /// count, so the down projection read stale rows). At 40 rows gemm_cm2's split-K reduction writes the copy. Checked per row.
    /// </summary>
    [Theory]
    [InlineData(12)]
    [InlineData(40)]
    public void SkinnyRowsMlpBlockMatchesCpu(int tokens)
    {
        Gpu.Require();
        const int Hidden = 1024;
        const int Inner = 4096;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, Hidden);
        var up = b.Add(tg.Const("b1", Rnd.F(Inner, 11, 0.5f), Inner), b.MatMul(x, tg.RandW("w1", DataType.F16, 0.06f, Inner, Hidden)));
        var gelu = b.Unary("Gelu", up);
        var down = b.Add(tg.Const("b2", Rnd.F(Hidden, 12, 0.5f), Hidden), b.MatMul(gelu, tg.RandW("w2", DataType.F16, 0.03f, Hidden, Inner)));
        b.Output("y", b.Add(down, x));
        var graph = b.Build();
        // A larger step first, so the copy's rows hold other values when the skinny step runs.
        long[] rows = [40, tokens];
        var steps = rows.Select((t, i) => new Step(t, 0, (x, Rnd.F(t * Hidden, 5 + i)))).ToList();

        var got = Diff.RunVulkan(graph, steps, maxTokens: 64, precision: MatrixPrecision.Fast);
        var want = Diff.RunCpu(graph, steps, maxTokens: 64);

        for (int s = 0; s < steps.Count; s++)
        {
            AssertRowsClose(got[s], want[s], Hidden, $"{rows[s]} rows: ");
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
