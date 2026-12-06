using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The query rows of the merged q / k norm + rope + cache write (CUDA's <c>rope_qkv</c>) as f16 Q · scale at the steps whose attention runs
/// <c>attn_prefill_native.cu</c> (#1571, <c>Q_F16</c> / <c>FN_Q16</c>, <c>SHARPLIGHT_ROPE_Q16</c>): the attention output of the graph is bit
/// for bit that of the same graph with the query rows also a graph output (which keeps them f32 and the attention's own
/// <c>fn_pack(q * FN_SCALE)</c>) at every step, decode steps (other kernels, f32 rows) and prompt steps alike, and matches the CPU reference.
/// f16 and f8e4m3_b32 caches, NeoX and GPT-J ropes, with and without the q / k norms, head sizes 64 / 128 / 256, a scale that is not
/// 1 / sqrt(D), and steps long enough for the tail split.
/// </summary>
public sealed class QueryHalfTests
{
    private const int Hq = 8;
    private const int Hkv = 2;

    [Theory]
    [InlineData(128, "f16", "neox", true, 0f, false)]
    [InlineData(128, "f8e4m3_b32", "neox", true, 0f, false)]
    [InlineData(64, "f16", "gptj", false, 0f, false)]
    [InlineData(256, "f8e4m3_b32", "gptj", true, 0f, false)]
    [InlineData(128, "f16", "gptj", false, 0.0917f, false)]
    [InlineData(128, "f16", "neox", true, 0f, true)]
    public void SameBitsAsF32Queries(int D, string cache, string style, bool norm, float scale, bool longSteps)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeAttention), "The device has no hand-written attention kernels.");
        var cacheType = DataType.Get(cache);
        float attentionScale = scale > 0 ? scale : 1f / MathF.Sqrt(D);
        int[] chunks = longSteps ? [2048, 1, 2100, 5] : [1, 150, 7, 300, 40, 600, 1];
        int ctx = chunks.Sum() + 64;
        (ComputeGraph Graph, Value Q, Value K, Value V, Value Pos) Build(bool queriesOut)
        {
            var tg = new TG();
            var T = TG.T;
            var qi = tg.InF("q", T, Hq, D);
            var ki = tg.InF("k", T, Hkv, D);
            var vi = tg.InF("v", T, Hkv, D);
            var pos = tg.In("pos", DataType.I32, T, 1);
            var rope = Attributes.From(("dims", D), ("base", 10000f), ("style", style));
            var q = tg.B.Emit1("Rope", [norm ? tg.B.RmsNorm(qi, tg.RandW("qn", DataType.F32, 1f, D), 1e-6f) : qi, pos], rope);
            var k = tg.B.Emit1("Rope", [norm ? tg.B.RmsNorm(ki, tg.RandW("kn", DataType.F32, 1f, D), 1e-6f) : ki, pos], rope);
            var kc = tg.State("kc", cacheType, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
            var vc = tg.State("vc", cacheType, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
            tg.B.CacheWrite(kc, k);
            tg.B.CacheWrite(vc, vi);
            tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, attentionScale));
            if (queriesOut)
            {
                tg.B.Output("qr", q);
            }

            return (tg.B.Build(), qi, ki, vi, pos);
        }

        List<Step> Steps(Value qi, Value ki, Value vi, Value pos)
        {
            int past = 0;
            var steps = new List<Step>();
            foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
            {
                var p = Enumerable.Range(0, c).Select(j => past + j).ToArray();
                steps.Add(new Step(c, past, (qi, Rnd.F(c * Hq * D, 10 + i)), (ki, Rnd.F(c * Hkv * D, 20 + i)), (vi, Rnd.F(c * Hkv * D, 30 + i)), (pos, p)));
                past += c;
            }

            return steps;
        }

        var half = Build(queriesOut: false);
        var full = Build(queriesOut: true);
        var halfSteps = Steps(half.Q, half.K, half.V, half.Pos);
        var fullSteps = Steps(full.Q, full.K, full.V, full.Pos);
        string what = $"D={D} {cache} {style} norm={norm} scale={attentionScale}";
        (string Label, int Variants)[] halfLaunches = [];
        Diff.Check("QueryHalf", half.Graph, halfSteps, atol: 5e-3, rtol: 2e-2, maxTokens: chunks.Max(), ctx: ctx, what: what,
            inspect: m => halfLaunches = [.. (m.Segments[0] as CudaSegment)?.LaunchVariantCounts ?? []]);
        if (Sharplight.Shaders.DiagnosticSwitches.RopeQueryHalf && !Sharplight.Shaders.DiagnosticSwitches.NoRopeQkv
            && Sharplight.Shaders.DiagnosticSwitches.RopeQkvWarpRows is not 0)
        {
            // The merged launch carries the f16 forms (two more variants) only where the attention takes them.
            Assert.Contains(halfLaunches, l => l.Label.StartsWith("rope+qkv+cache_write", StringComparison.Ordinal) && l.Variants == 4);
        }

        var a = Diff.RunVulkan(half.Graph, halfSteps, maxTokens: chunks.Max(), ctx: ctx);
        var b = Diff.RunVulkan(full.Graph, fullSteps, maxTokens: chunks.Max(), ctx: ctx);
        for (int s = 0; s < chunks.Length; s++)
        {
            int n = a[s].Length;
            for (int i = 0; i < n; i++)
            {
                Assert.True(BitConverter.SingleToInt32Bits(a[s][i]) == BitConverter.SingleToInt32Bits(b[s][i]),
                    $"{what} step {s} ({chunks[s]} rows) o[{i}]: f16 queries {a[s][i]:R} vs f32 {b[s][i]:R}");
            }
        }
    }

    /// <summary>
    /// A lookahead attention (#1926, pi0-FAST's / PaliGemma's bidirectional prefix) over the merged launch: its passes with lookahead rows run
    /// a launch of their own that reads f32 query rows, so <c>rope_qkv</c> stores f16 rows only at the passes without them, where the plain launch
    /// runs <c>attn_prefill_native.cu</c>. Regression: the plain launch's choice alone decided it, so a long prefix pass got f16 rows read as
    /// f32 (pi0fast-libero's greedy tokens with an f16 cache). Steps: a prefix of one block, decode rows, a plain pass long enough for the native
    /// kernel, and a pass with a block after cached rows, at head sizes 128 and 256 (Gemma's) with one or two key-value heads.
    /// </summary>
    [Theory]
    [InlineData(256, 1)]
    [InlineData(128, 2)]
    public void LookaheadPassesReadF32Queries(int D, int hkv)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeAttention), "The device has no hand-written attention kernels.");
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, hkv, D);
        var vi = tg.InF("v", T, hkv, D);
        var pos = tg.In("pos", DataType.I32, T, 1);
        var look = tg.B.Input("look", InputRole.AttentionLookahead, DataType.I32, new Shape(Dim.Sym(WellKnown.LookaheadSymbol)));
        var rope = Attributes.From(("dims", D), ("base", 10000f), ("style", "neox"));
        var q = tg.B.Emit1("Rope", [qi, pos], rope);
        var k = tg.B.Emit1("Rope", [ki, pos], rope);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), hkv, D);
        tg.B.CacheWrite(kc, k);
        tg.B.CacheWrite(vc, vi);
        tg.B.RuntimeScalar(WellKnown.PastScalar);
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [q, kc, vc, look],
            Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", WellKnown.PastScalar), ("lookahead", true))));
        var graph = tg.B.Build();

        // (rows, block (first row, rows) whose rows see each other, or none)
        (int Rows, (int First, int Count)? Block)[] passes = [(560, (0, 560)), (1, null), (1, null), (300, null), (1, null), (200, (20, 150))];
        int past = 0;
        var steps = new List<Step>();
        foreach (var ((rows, block), i) in passes.Select((p, i) => (p, i)))
        {
            int[] entries = [0];
            if (block is var (first, count))
            {
                entries = new int[rows];
                for (int j = 0; j < count; j++)
                {
                    entries[first + j] = count - 1 - j;
                }
            }

            var p = Enumerable.Range(0, rows).Select(j => past + j).ToArray();
            steps.Add(new Step(rows, past, (qi, Rnd.F(rows * Hq * D, 10 + i)), (ki, Rnd.F(rows * hkv * D, 20 + i)), (vi, Rnd.F(rows * hkv * D, 30 + i)),
                (pos, p), (look, entries))
            {
                Symbols = new Dictionary<string, long> { [WellKnown.LookaheadSymbol] = entries.Length },
            });
            past += rows;
        }

        Diff.Check("QueryHalf.lookahead", graph, steps, atol: 5e-3, rtol: 2e-2, maxTokens: passes.Max(p => p.Rows), ctx: past + 64, what: $"D={D} hkv={hkv}");
    }
}
