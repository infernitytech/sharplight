using Sharplight.Graph;
using Sharplight.Metal;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Bidirectional multi-sequence CachedAttention with per-row sliding windows (<see cref="StandardOps.RowWindowAttribute"/>, #888: DSpark's
/// DeepSeek-V4 drafter blocks): query row at position p sees its slot's keys k with p − k &lt; window and every later row of its run. The CPU
/// oracle against a direct float64 evaluation, then the GPU (Vulkan, or CUDA / Metal with <c>SHARPLIGHT_TEST_PROVIDER</c>) against the CPU over
/// the kernels that serve it: <c>decode</c> (runs up to the decode kernel's rows), <c>fa_mqa</c> (one K = V row for many query heads) and the
/// per-(head, query) <c>main</c> (longer steps).
/// </summary>
public sealed class RowWindowAttentionTests
{
    private const int Window = 10;
    private const int Slots = 3;
    private const int SlotContext = 128;
    private const int BlockSize = 16;

    /// <summary>
    /// Steps of (slot, rows) runs: steps of more than 64 rows (the <c>main</c> kernel; the first one starts the script, so a kernel path that
    /// ignores the per-row window fails at once), blocks of 4-8 rows past the window and single rows (<c>decode</c> / <c>fa_mqa</c>).
    /// </summary>
    private static readonly (int Slot, int Tokens)[][] Script =
    [
        [(0, 40), (1, 30), (2, 6)],
        [(0, 4), (1, 8), (2, 15)],
        [(0, 8), (1, 1), (2, 4)],
        [(0, 20), (1, 40), (2, 9)],
        [(0, 1), (1, 7), (2, 8)],
    ];

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void CpuMatchesDirectEvaluation(bool sharedKv, bool paged)
    {
        const int D = 16, Hq = 8;
        int hkv = sharedKv ? 1 : 2;
        var (g, steps, data) = Build("f32", D, Hq, hkv, sharedKv, paged, sinks: true);
        var outputs = Diff.RunCpu(g, steps, maxTokens: 96, ctx: Context(paged));
        var cache = Enumerable.Range(0, Slots).Select(_ => new List<(float[] K, float[] V)>()).ToArray();
        float scale = 1f / MathF.Sqrt(D);
        double worst = 0;
        for (int si = 0; si < Script.Length; si++)
        {
            var (q, k, v, sinkLogits) = data[si];
            int row = 0;
            var rowsOfRun = new List<(int Slot, int Own, int End)>();
            foreach (var (slot, n) in Script[si])
            {
                int start = cache[slot].Count;
                for (int i = 0; i < n; i++, row++)
                {
                    cache[slot].Add((k[(row * hkv * D)..((row + 1) * hkv * D)], v[(row * hkv * D)..((row + 1) * hkv * D)]));
                    rowsOfRun.Add((slot, start + i, start + n - 1));
                }
            }

            for (int t = 0; t < rowsOfRun.Count; t++)
            {
                var (slot, own, end) = rowsOfRun[t];
                int first = Math.Max(0, own - Window + 1);
                for (int h = 0; h < Hq; h++)
                {
                    int hk = h / (Hq / hkv);
                    var scores = new double[end - first + 1];
                    for (int j = first; j <= end; j++)
                    {
                        double s = 0;
                        for (int d = 0; d < D; d++)
                        {
                            s += q[(t * Hq + h) * D + d] * (double)cache[slot][j].K[hk * D + d];
                        }

                        scores[j - first] = s * scale;
                    }

                    double max = Math.Max(scores.Max(), sinkLogits[h]);
                    double sum = Math.Exp(sinkLogits[h] - max) + scores.Sum(s => Math.Exp(s - max));
                    for (int d = 0; d < D; d++)
                    {
                        double o = 0;
                        for (int j = first; j <= end; j++)
                        {
                            o += Math.Exp(scores[j - first] - max) / sum * cache[slot][j].V[hk * D + d];
                        }

                        worst = Math.Max(worst, Math.Abs(o - outputs[si][(t * Hq + h) * D + d]));
                    }
                }
            }
        }

        Assert.True(worst < 1e-5, $"CPU row-window attention is {worst:E2} off the direct evaluation");
    }

    [Theory]
    [InlineData("f16", 64, 8, 2, false, false)]
    [InlineData("f16", 64, 8, 2, false, true)]
    [InlineData("f32", 64, 4, 4, false, true)]
    [InlineData("q8_0", 64, 8, 2, false, true)]
    [InlineData("f16", 128, 16, 4, false, true)]
    [InlineData("f16", 64, 16, 1, true, true)]    // one K = V row for 16 query heads: fa_mqa
    [InlineData("f16", 512, 16, 1, true, true)]   // DeepSeek-V4's head size
    [InlineData("q8_0", 64, 16, 1, true, false)]
    public void GpuMatchesCpu(string cacheType, int D, int Hq, int Hkv, bool sharedKv, bool paged)
    {
        Gpu.Require();
        var (g, steps, _) = Build(cacheType, D, Hq, Hkv, sharedKv, paged, sinks: sharedKv);
        var (atol, rtol) = cacheType switch { "q8_0" => (5e-3, 1e-2), _ => (2e-3, 5e-3) };
        Diff.Check("CachedAttention.row_window", g, steps, atol: atol, rtol: rtol, maxTokens: 96, ctx: Context(paged),
            what: $"{cacheType} D={D} Hq={Hq} Hkv={Hkv} shared={sharedKv} paged={paged}");
    }

    /// <summary>
    /// The forms above compile for Apple GPU families without a Mac (compile-only Metal profile devices lower every segment and compile its
    /// kernels to MSL as an opened device would): Metal takes <c>decode</c> and <c>main</c> (no <c>fa_mqa</c>: it needs the 16x16 matrix units).
    /// </summary>
    [Theory]
    [InlineData("apple7", "13")]
    [InlineData("apple10", "26")]
    public void CompilesForMetalProfiles(string family, string driver)
    {
        var profile = new MetalProvider().CreateKnownProfile(family, new KnownDeviceOptions { Driver = driver });
        using var device = new MetalProfileDevice(profile, new DeviceOptions());
        foreach (var (cacheType, D, Hq, Hkv, sharedKv) in (ReadOnlySpan<(string, int, int, int, bool)>)
                 [("f16", 64, 8, 2, false), ("q8_0", 64, 8, 2, false), ("f32", 64, 4, 4, false), ("f16", 64, 16, 1, true), ("f16", 512, 16, 1, true)])
        {
            var (g, _, _) = Build(cacheType, D, Hq, Hkv, sharedKv, paged: true, sinks: sharedKv);
            using var model = CompiledModel.Compile(g, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions
                {
                    MaxTokens = 96, ContextLength = Context(paged: true),
                    SymbolBounds = new Dictionary<string, long> { ["R"] = 96, [WellKnown.RunSymbol] = 96 },
                },
                DeviceReserveBytes = 0,
            });
            Assert.False(model.CanExecute);
        }
    }

    private static long Context(bool paged) => paged ? Slots * SlotContext / BlockSize * BlockSize : Slots * SlotContext;

    private static (ComputeGraph Graph, List<Step> Steps, List<(float[] Q, float[] K, float[] V, float[] Sinks)> Data) Build(
        string cacheType, int D, int Hq, int Hkv, bool sharedKv, bool paged, bool sinks)
    {
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var type = DataType.Get(cacheType);
        var kc = tg.State("kc", type, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        Value vc = kc;
        if (!sharedKv)
        {
            vc = tg.State("vc", type, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
            tg.B.CacheWrite(vc, tg.InF("v", T, Hkv, D));
        }

        tg.B.RuntimeScalar("n_past");
        var attrs = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("causal", false), ("window", (long)Window),
            (StandardOps.RowWindowAttribute, true));
        float[] sinkLogits = Rnd.F(Hq, 99, 2f);
        Value[] inputs = [qi, kc, vc];
        if (sinks)
        {
            inputs = [qi, kc, vc, tg.WF("sinks", sinkLogits, Hq)];
            attrs = attrs.With("sinks", true);
        }
        else
        {
            sinkLogits = [.. Enumerable.Repeat(float.NegativeInfinity, Hq)];
        }

        tg.B.Output("o", tg.B.Emit1("CachedAttention", inputs, attrs));
        var g = paged ? MultiSequence.Transform(tg.B.Build(), Slots, BlockSize, SlotContext / BlockSize).Graph : MultiSequence.Transform(tg.B.Build(), Slots).Graph;
        Value In(string name) => g.Inputs.Single(v => v.Name == name);

        // Each slot's blocks are a shuffled run of the pool (positions of a slot live in non-contiguous blocks).
        int blocksPerSlot = SlotContext / BlockSize;
        var table = Enumerable.Range(0, Slots * blocksPerSlot).Select(i => (i * 7 + 3) % (Slots * blocksPerSlot)).ToArray();
        var length = new int[Slots];
        var steps = new List<Step>();
        var data = new List<(float[], float[], float[], float[])>();
        int seed = 20;
        foreach (var step in Script)
        {
            int rows = step.Sum(x => x.Tokens);
            var seqRows = new int[rows * 4];
            var runEnds = new int[rows * 4];
            var runs = new int[step.Length * 4];
            int r = 0;
            for (int u = 0; u < step.Length; u++)
            {
                var (slot, n) = step[u];
                for (int i = 0; i < n; i++, r++)
                {
                    seqRows[r * 4] = runEnds[r * 4] = slot;
                    seqRows[r * 4 + 1] = length[slot] + i;
                    runEnds[r * 4 + 1] = length[slot] + n - 1;
                    seqRows[r * 4 + 2] = runEnds[r * 4 + 2] = n;
                    seqRows[r * 4 + 3] = runEnds[r * 4 + 3] = u;
                }

                runs[u * 4] = slot;
                runs[u * 4 + 1] = r - n;
                runs[u * 4 + 2] = n;
                runs[u * 4 + 3] = length[slot];
                length[slot] += n;
            }

            var q = Rnd.F((long)rows * Hq * D, seed++, 4f);
            var k = Rnd.F((long)rows * Hkv * D, seed++);
            var v = sharedKv ? k : Rnd.F((long)rows * Hkv * D, seed++);
            var stepInputs = new List<(Value, Array)>
            {
                (In("q"), q),
                (In("k"), k),
                (In(MultiSequence.RowsInput), seqRows),
                (In(MultiSequence.RunEndRowsInput), runEnds),
                (In("sequence_runs"), runs),
            };
            if (!sharedKv)
            {
                stepInputs.Add((In("v"), v));
            }

            if (paged)
            {
                stepInputs.Add((In(MultiSequence.BlockTableInput), table));
            }

            steps.Add(new Step(rows, 0, [.. stepInputs]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
            data.Add((q, k, v, sinkLogits));
        }

        return (g, steps, data);
    }
}
