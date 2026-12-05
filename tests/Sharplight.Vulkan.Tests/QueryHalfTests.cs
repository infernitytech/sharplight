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
}
