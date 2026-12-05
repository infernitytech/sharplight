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
