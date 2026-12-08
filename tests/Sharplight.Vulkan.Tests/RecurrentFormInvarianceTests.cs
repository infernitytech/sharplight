using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The recurrent ops compute the same bits in the single-sequence form (sessions), the multi-sequence form (batch decoders) and its
/// rollback form (speculative decoders): greedy speculative output equals plain decoding only then. Each form is another compile of the
/// kernels, and a compiler may contract a plain sum of products differently in each (#438: NVRTC in <c>conv1d_tokens</c>).
/// </summary>
public sealed class RecurrentFormInvarianceTests
{
    private const int RollbackRows = 4;

    /// <summary>Rows per step: the walking kernels, the token-parallel and chunked ones, and passes that continue a state.</summary>
    private static readonly int[] s_chunks = [16, 1, 5, 12, 2, 1, 40, 3, 70];

    /// <summary>Channels, taps, SiLU, bias, window type (bf16 / f16: #2313, inputs rounded to it in every kernel).</summary>
    [Theory]
    [InlineData(48, 4, false, false, "f32")]
    [InlineData(128, 4, true, false, "f32")]
    [InlineData(128, 4, true, true, "f32")]
    [InlineData(96, 2, false, true, "f32")]
    [InlineData(16, 6, false, false, "f32")]
    [InlineData(40, 24, true, true, "f32")]   // long filters: conv1d_tokens' per-tap loads (CONV_STATE_LOADS, #1955)
    [InlineData(64, 128, false, false, "f32")]   // Evo2's HCL filter length; the register windows did not compile (#1955)
    [InlineData(160, 4, true, false, "bf16")]
    [InlineData(48, 4, false, true, "f16")]
    [InlineData(40, 24, true, false, "bf16")]
    public void CausalConv(int channels, int taps, bool silu, bool bias, string stateType)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels);
        var w = tg.RandW("w", DataType.F32, 1f, channels, taps);
        var state = tg.State("cs", DataType.Get(stateType), StateKind.Recurrent, taps - 1, channels);
        Value[] inputs = bias ? [x, w, state, tg.RandW("b", DataType.F32, 1f, channels)] : [x, w, state];
        tg.B.Output("y", tg.B.Emit("CausalConv1d", inputs, Attributes.From(("activation", silu ? "silu" : "none"), ("bias", bias)), writes: [state])[0]);
        Check(tg.B.Build(), (n, seed) => Random(n, seed, 1f, (x, channels)));
    }

    /// <summary>ModalScan (StripedHyena): channels, poles.</summary>
    [Theory]
    [InlineData(48, 8)]
    [InlineData(37, 3)]
    public void ModalScan(int channels, int poles)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels);
        var state = tg.State("ms", DataType.F32, StateKind.Recurrent, channels, poles, 2);
        Value[] inputs = [x, tg.WF("poles", SsmTests.ModalPoles(channels, poles, 5), channels, poles, 2),
            tg.WF("residues", Rnd.F((long)channels * poles * 2, 6, 0.5f), channels, poles, 2), state];
        tg.B.Output("y", tg.B.Emit("ModalScan", inputs, null, writes: [state])[0]);
        Check(tg.B.Build(), (n, seed) => Random(n, seed, 1f, (x, channels)));
    }

    /// <summary>Key heads, value heads, key and value width, state type.</summary>
    [Theory]
    [InlineData(2, 4, 16, 8, "f32")]
    [InlineData(1, 3, 128, 128, "f32")]
    [InlineData(2, 4, 64, 64, "bf16")]
    public void GatedDeltaRule(int hk, int hv, int dk, int dv, string stateType)
    {
        var tg = new TG();
        var t = TG.T;
        var q = tg.InF("q", t, hk, dk);
        var k = tg.InF("k", t, hk, dk);
        var v = tg.InF("v", t, hv, dv);
        var g = tg.InF("g", t, hv);
        var beta = tg.InF("beta", t, hv);
        var st = tg.State("st", DataType.Get(stateType), StateKind.Recurrent, hv, dv, dk);
        tg.B.Output("y", tg.B.Emit("GatedDeltaRule", [q, k, v, g, beta, st], Attributes.From(("scale", 1f)), writes: [st])[0]);
        Check(tg.B.Build(), (n, seed) => Random(n, seed, 0.1f, (q, hk * dk), (k, hk * dk), (v, hv * dv), (g, hv), (beta, hv)));
    }

    /// <summary>
    /// A gated delta rule read only by a per-head gated RmsNorm that writes an fp8 projection's E4M3 rows (#1229): every form stores the
    /// rule's output as bf16 from the same step size on, so the forms still agree bit for bit.
    /// </summary>
    [Fact]
    public void GatedDeltaRuleIntoFp8GatedNorm()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(Sharplight.Runtime.DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        const int Hk = 1, Hv = 2, Dk = 128, Dv = 128;
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        var q = tg.InF("q", t, Hk, Dk);
        var k = tg.InF("k", t, Hk, Dk);
        var v = tg.InF("v", t, Hv, Dv);
        var g = tg.InF("g", t, Hv);
        var beta = tg.InF("beta", t, Hv);
        var z = tg.InF("z", t, Hv * Dv);
        var st = tg.State("st", DataType.F32, StateKind.Recurrent, Hv, Dv, Dk);
        var o = b.Emit("GatedDeltaRule", [b.L2Norm(q, 1e-6f), b.L2Norm(k, 1e-6f), v, g, beta, st], Attributes.From(("scale", 1f / MathF.Sqrt(Dk))), writes: [st])[0];
        var gated = b.Mul(b.RmsNorm(o, tg.RandW("nw", DataType.F32, 1f, Dv), 1e-6f), b.Silu(b.Reshape(z, 0, Hv, Dv)));
        var w = tg.W("wo", DataType.F8E4M3_B128, new Shape(256, Hv * Dv), Rnd.WeightBytes(DataType.F8E4M3_B128, 256L * Hv * Dv, 61, 0.05f));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)Hv * Dv), w));
        Check(b.Build(), (n, seed) => Random(n, seed, 0.1f, (q, Hk * Dk), (k, Hk * Dk), (v, Hv * Dv), (g, Hv), (beta, Hv), (z, Hv * Dv)));
    }

    /// <summary>
    /// A gated DeltaNet mixer (conv over q / k / v channels, q / k / v views, L2 norms, the rule) under
    /// <see cref="Sharplight.Runtime.MatrixPrecision.Reduced"/> (#1248): every form's conv stores v as bf16 from the same step size on and
    /// every form's rule loads it so (the single form with the conv's q / k planes, the rollback form without), so the forms agree bit for bit.
    /// With <paramref name="projected"/>, x is the product of an fp8 in-projection (#1305): on the CUDA FP8 GEMM of Ada it stores x as bf16
    /// from its native tiles' rows on, and every form's conv kernels load it so. With <paramref name="bf16States"/>, the conv window and
    /// the rule's state are bf16, as a Reduced load declares them (#2313).
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void ConvIntoGatedDeltaRuleReduced(bool projected, bool bf16States)
    {
        var stateType = bf16States ? DataType.BF16 : DataType.F32;
        const int Hk = 2, Hv = 2, Dk = 128, Dv = 128, Taps = 4, Hidden = 512;
        int keyWidth = Hk * Dk, channels = (2 * keyWidth) + (Hv * Dv);
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        var input = tg.InF(projected ? "h" : "x", t, projected ? Hidden : channels);
        var x = projected
            ? b.MatMul(input, tg.W("wqkv", DataType.F8E4M3_B128, new Shape(channels, Hidden), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)channels * Hidden, 71, 0.05f)))
            : input;
        var g = tg.InF("g", t, Hv);
        var beta = tg.InF("beta", t, Hv);
        var cs = tg.State("cs", stateType, StateKind.Recurrent, Taps - 1, channels);
        var st = tg.State("st", stateType, StateKind.Recurrent, Hv, Dv, Dk);
        var mixed = b.Emit("CausalConv1d", [x, tg.RandW("cw", DataType.F32, 1f, channels, Taps), cs], Attributes.From(("activation", "silu")), writes: [cs])[0];
        var q = b.L2Norm(b.Reshape(b.Slice(mixed, 1, 0, keyWidth), 0, Hk, Dk), 1e-6f);
        var k = b.L2Norm(b.Reshape(b.Slice(mixed, 1, keyWidth, keyWidth), 0, Hk, Dk), 1e-6f);
        var v = b.Reshape(b.Slice(mixed, 1, 2L * keyWidth, (long)Hv * Dv), 0, Hv, Dv);
        b.Output("y", b.Emit("GatedDeltaRule", [q, k, v, g, beta, st], Attributes.From(("scale", 1f / MathF.Sqrt(Dk))), writes: [st])[0]);
        Check(b.Build(), (n, seed) =>
        [
            (input, Rnd.F((long)n * (projected ? Hidden : channels), seed)),
            (g, Rnd.F((long)n * Hv, seed + 1).Select(e => -Math.Abs(e) * 0.1f).ToArray()),
            (beta, Rnd.F((long)n * Hv, seed + 2).Select(Math.Abs).ToArray()),
        ], allowReducedPrecision: true);
    }

    /// <summary>The selective scans and RWKV recurrences of <see cref="RecurrentState16Tests"/>.</summary>
    [Theory]
    [InlineData("SelectiveScan", "f32")]
    [InlineData("SelectiveScan1", "f32")]
    [InlineData("Wkv7", "f32")]
    [InlineData("Wkv6", "f32")]
    public void ScansAndRwkv(string op, string stateType)
    {
        Gpu.Require();
        var (graph, inputs) = RecurrentState16Tests.Build(op, DataType.Get(stateType));
        Check(graph, (n, seed) => RecurrentState16Tests.Inputs(op, inputs, n, seed));
    }

    private static (Value V, Array Data)[] Random(int rows, int seed, float scale, params (Value V, int Width)[] inputs)
        => [.. inputs.Select((x, i) => (x.V, (Array)Rnd.F((long)rows * x.Width, seed + i, scale)))];

    private static void Check(ComputeGraph single, Func<int, int, (Value V, Array Data)[]> inputs, bool allowReducedPrecision = false)
    {
        Gpu.Require();
        Assert.Equal(Run(single, null), Run(MultiSequence.Transform(single, 1).Graph, false));
        Assert.Equal(Run(single, null), Run(MultiSequence.Transform(single, 1, 0, 0, RollbackRows).Graph, true));

        // rollback: null = the single-sequence graph.
        float[] Run(ComputeGraph g, bool? rollback)
        {
            Value In(string name) => g.Inputs.Single(v => v.Name == name);
            var steps = new List<Step>();
            int first = 0;
            foreach (int n in s_chunks)
            {
                var data = inputs(n, 100 * steps.Count).Select(x => (In(x.V.Name), x.Data)).ToList();
                if (rollback is not null)
                {
                    data.Add((In(MultiSequence.RowsInput), Enumerable.Range(0, n).SelectMany(i => new[] { 0, first + i, n, 0 }).ToArray()));
                    data.Add((In("sequence_runs"), new[] { 0, 0, n, first }));
                }

                if (rollback == true)
                {
                    data.Add((In("sequence_commits"), new int[4]));
                }

                steps.Add(new Step(n, first, [.. data]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = 1 } });
                first += n;
            }

            return [.. Diff.RunVulkan(g, steps, maxTokens: 128, allowReducedPrecision: allowReducedPrecision).SelectMany(x => x)];
        }
    }
}
