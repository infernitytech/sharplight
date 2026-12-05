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

        double scale = want[0].Max(v => Math.Abs((double)v));
        for (int i = 0; i < want[0].Length; i++)
        {
            Assert.True(Math.Abs(got[0][i] - want[0][i]) <= 0.01 * scale, $"[{i}] {got[0][i]} vs {want[0][i]} (largest output {scale})");
        }
    }
}
