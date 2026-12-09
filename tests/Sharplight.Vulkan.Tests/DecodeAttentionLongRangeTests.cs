using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Decode attention's batches of several key rows in long key ranges (#2479, <c>DEC_LONG_R</c> / <c>DEC_LONG_KEYS</c> of
/// <c>attention.slang:decode</c>): a range of at least <c>DEC_LONG_KEYS</c> keys runs whole batches of <c>DEC_LONG_R</c> rows per lane
/// group, then its last keys in batches of <c>DEC_R</c> rows. Metal's lowering sets the form for ranges no test context reaches, so a
/// child run sets it for ranges of 16 keys (<c>SHARPLIGHT_ATTN_DECODE_MACROS</c>) and compares decode rows with the CPU at contexts
/// whose ranges end in whole batches, in one short batch and in a partly filled one.
/// </summary>
public sealed class DecodeAttentionLongRangeTests
{
    private const int Hq = 8;
    private const int Hkv = 2;
    private const int D = 128;

    private static (ComputeGraph Graph, Value Q, Value K, Value V) Build()
    {
        var tg = new TG();
        var b = tg.B;
        var qi = tg.InF("q", TG.T, Hq, D);
        var ki = tg.InF("k", TG.T, Hkv, D);
        var vi = tg.InF("v", TG.T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        b.CacheWrite(kc, ki);
        b.CacheWrite(vc, vi);
        b.Output("o", b.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(D)));
        return (b.Build(), qi, ki, vi);
    }

    /// <summary>
    /// Decode steps of one row after <paramref name="first"/> context rows against the CPU: <paramref name="steps"/> consecutive steps,
    /// so the key count passes through every remainder of a batch.
    /// </summary>
    [Theory]
    [InlineData(5, 20)]
    [InlineData(120, 20)]
    [InlineData(1500, 20)]
    public void DecodeRowsMatchCpu(int first, int steps)
    {
        Gpu.Require();
        var (graph, q, k, v) = Build();
        int rows = first + steps;
        var qs = Rnd.F((long)rows * Hq * D, 91);
        var ks = Rnd.F((long)rows * Hkv * D, 92);
        var vs = Rnd.F((long)rows * Hkv * D, 93);
        for (int i = 0; i < qs.Length; i++)
        {
            qs[i] *= 4f;   // scores spread over several units: rows that raise the running maximum and rows far below it
        }

        var run = new List<Step> { new(first, 0, (q, qs[..(first * Hq * D)]), (k, ks[..(first * Hkv * D)]), (v, vs[..(first * Hkv * D)])) };
        for (int s = 0; s < steps; s++)
        {
            int r = first + s;
            run.Add(new Step(1, r, (q, qs[(r * Hq * D)..((r + 1) * Hq * D)]), (k, ks[(r * Hkv * D)..((r + 1) * Hkv * D)]), (v, vs[(r * Hkv * D)..((r + 1) * Hkv * D)])));
        }

        var gpu = Diff.RunVulkan(graph, [.. run], maxTokens: 2048, ctx: 2048);
        var cpu = Diff.RunCpu(graph, [.. run], maxTokens: 2048, ctx: 2048);
        for (int s = 1; s < run.Count; s++)
        {
            for (int i = 0; i < Hq * D; i++)
            {
                // f16 keys and values on the GPU as on the CPU; the sums differ in their order.
                Assert.True(float.IsFinite(gpu[s][i]) && Math.Abs(gpu[s][i] - cpu[s][i]) <= 2e-3,
                    $"first={first} step {s}: [{i / D}, {i % D}] {gpu[s][i]} vs {cpu[s][i]}");
            }
        }
    }

    /// <summary>The same rows with batches of two rows per lane group in every range of 16 keys or more (a child run).</summary>
    [Fact]
    public void TwoRowBatchesInLongRangesMatchCpu()
    {
        Gpu.Require();
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeExtraMacros.Count > 0, "This is the child run, or the switch is set.");
        ChildTestRun.Run(typeof(DecodeAttentionLongRangeTests), nameof(DecodeRowsMatchCpu),
            new Dictionary<string, string> { ["SHARPLIGHT_ATTN_DECODE_MACROS"] = "DEC_LONG_R=2,DEC_LONG_KEYS=16" }, 3);
    }
}
