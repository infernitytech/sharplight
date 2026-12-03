using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The operand parts of the chunked delta rule (#1228): one f16 part where the rule's values come from a projection on non-f32 weights
/// (bf16 / f16 / FP8 / quantized checkpoints), two parts for f32 weights and values without a projection in reach. The mixer as
/// GatedDeltaNetAttention builds it: in-projection, causal conv1d (SiLU), q / k / v sliced and reshaped, q / k L2-normalized.
/// </summary>
public sealed class DeltaChunkPartsTests
{
    [Theory]
    [InlineData("f32", false)]
    [InlineData("bf16", true)]
    [InlineData("f16", true)]
    [InlineData("q8_0", true)]
    public void ValuesFromRoundedWeightsTakeOnePart(string weightType, bool rounded)
    {
        var v = Mixer(DataType.Get(weightType));
        Assert.Equal(rounded, GraphLowerer.DeltaRuleFromRoundedWeights(v));
    }

    [Fact]
    public void ValuesWithoutProjectionKeepTwoParts()
    {
        var v = Mixer(null);
        Assert.False(GraphLowerer.DeltaRuleFromRoundedWeights(v));
    }

    /// <summary>The delta rule's value input of a 2 x 64 / 2 x 64 mixer; <paramref name="weightType"/> null: no in-projection.</summary>
    private static Value Mixer(DataType? weightType)
    {
        const int hk = 2, hv = 2, dk = 64, dv = 64, kernel = 4, hidden = 64;
        var tg = new TG();
        var b = tg.B;
        int keyWidth = hk * dk;
        int channels = (2 * keyWidth) + (hv * dv);
        var x = weightType is { } type ? b.MatMul(tg.InF("h", TG.T, hidden), tg.RandW("qkv", type, 0.05f, channels, hidden)) : tg.InF("x", TG.T, channels);
        var cw = tg.RandW("cw", DataType.F32, 1f, channels, kernel);
        var cs = tg.State("cs", DataType.F32, StateKind.Recurrent, kernel - 1, channels);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, hv, dv, dk);
        var mixed = b.Emit("CausalConv1d", [x, cw, cs], Attributes.From(("activation", "silu")), writes: [cs])[0];
        var q = b.L2Norm(b.Reshape(b.Slice(mixed, 1, 0, keyWidth), 0, hk, dk), 1e-6f);
        var k = b.L2Norm(b.Reshape(b.Slice(mixed, 1, keyWidth, keyWidth), 0, hk, dk), 1e-6f);
        var v = b.Reshape(b.Slice(mixed, 1, 2L * keyWidth, (long)hv * dv), 0, hv, dv);
        var o = b.Emit("GatedDeltaRule", [q, k, v, tg.InF("g", TG.T, hv), tg.InF("b", TG.T, hv), st], Attributes.From(("scale", 1f / MathF.Sqrt(dk))), writes: [st])[0];
        b.Output("o", o);
        b.Build();
        return v;
    }
}
