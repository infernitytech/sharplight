using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Generated elementwise kernels with four consecutive elements per thread (#2818, #2889; <c>SHARPLIGHT_ELEMENTWISE_VEC4</c>): <c>float4</c>
/// loads and stores of inputs dense along the last axis, inputs broadcast along it, and inputs read element by element (a slice at an
/// offset that is no multiple of four, an f16 input) in the same kernel, against the CPU. The groups are larger than a launch batch's
/// parts, so each runs as a launch of its own (the vectorized form). The lowering picks the form on CUDA, HIP and NVIDIA Ada / Blackwell
/// on Vulkan (<c>SHARPLIGHT_TEST_PROVIDER=cuda|hip|vulkan</c>); on Metal and other Vulkan devices run with <c>SHARPLIGHT_ELEMENTWISE_VEC4=1</c>
/// (<c>SHARPLIGHT_DUMP_KERNELS</c> shows <c>LOAD16AF</c> / <c>STORE16A</c> in the elementwise kernels).
/// </summary>
public sealed class ElementwiseVectorTests
{
    private const int Streams = 4;
    private const int H = 2048;

    [Theory]
    [InlineData(1)]
    [InlineData(37)]
    [InlineData(300)]
    public void VectorizedGroupsMatchTheCpu(int t)
    {
        Gpu.Require();
        var tg = new TG();
        var b = tg.B;
        // The groups read and write activations (concatenations, a group's value read by a concatenation): the float4 accesses are for
        // the activation arena only, segment inputs and outputs are read and written element by element.
        var xa = tg.InF("xa", TG.T, Streams / 2, H);
        var xb = tg.InF("xb", TG.T, Streams / 2, H);
        var x = b.Concat(1, xa, xb);
        var y = tg.InF("y", TG.T, 1, H);
        var inject = tg.InF("inject", TG.T, Streams, 1);
        var wa = tg.InF("wa", TG.T, H);
        var wb = tg.InF("wb", TG.T, 6);
        var half = tg.In("half", DataType.F16, TG.T, H);
        var w = tg.RandW("w", DataType.F32, 1f, Streams, H);
        // The hyper-connection injection: x dense, y broadcast over the streams, inject broadcast along the last axis.
        var streams = b.Add(x, b.Mul(y, inject));
        b.Output("streams", b.Concat(1, streams, xa));
        // A dense input times a weight broadcast over the rows, through a sigmoid.
        b.Output("weighted", b.Concat(1, b.Sigmoid(b.Mul(x, w)), xb));
        // A slice two values into each row of an activation (8-byte offset, rows of 2,054 values: read element by element), an f16 input.
        var shifted = b.Slice(b.Concat(1, wb, wa), 1, 2, H);
        var mixed = b.Add(b.Mul(shifted, b.Reshape(y, 0, H)), b.Emit1("Cast", [half], Attributes.From(("type", "f32"))));
        b.Output("mixed", b.Concat(0, mixed, wa));
        var graph = b.Build();
        var halves = Rnd.F((long)t * H, 5).Select(v => (Half)v).ToArray();
        var step = new Step(t, 0, (xa, Rnd.F((long)t * Streams / 2 * H, 1)), (xb, Rnd.F((long)t * Streams / 2 * H, 6)), (y, Rnd.F((long)t * H, 2)),
            (inject, Rnd.F((long)t * Streams, 3)), (wa, Rnd.F((long)t * H, 4)), (wb, Rnd.F((long)t * 6, 7)), (half, halves));
        var got = Diff.RunVulkan(graph, [step], maxTokens: 512);
        var want = Diff.RunCpu(graph, [step], maxTokens: 512);
        for (int o = 0; o < want.Count; o++)
        {
            Assert.Equal(want[o].Length, got[o].Length);
            for (int i = 0; i < want[o].Length; i++)
            {
                Assert.True(Math.Abs(got[o][i] - want[o][i]) <= 1e-5f + (1e-5f * Math.Abs(want[o][i])), $"T={t}: output {o}[{i}] {got[o][i]} vs {want[o][i]}");
            }
        }
    }
}
