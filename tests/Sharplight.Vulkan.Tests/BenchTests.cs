using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// GPU micro-benchmarks (per-dispatch timestamps). Run with SHARPLIGHT_BENCH=1:
/// <c>SHARPLIGHT_BENCH=1 dotnet run --project tests/Sharplight.Vulkan.Tests -- -class Sharplight.Vulkan.Tests.BenchTests</c>
/// </summary>
public sealed class BenchTests
{
    private static void RequireBench()
    {
        Gpu.RequireVulkan();
        Assert.SkipUnless(TestSwitches.BenchmarksEnabled, "set SHARPLIGHT_BENCH=1 to run benchmarks");
        GpuNeighbours.WarnIfShared();
    }

    /// <summary>
    /// As <see cref="RequireBench"/>, also on the CUDA and Metal providers (<c>SHARPLIGHT_TEST_PROVIDER=cuda|metal</c>), for benchmarks that
    /// compare the compiles (Metal since #1046).
    /// </summary>
    private static void RequireBenchVulkanOrCuda()
    {
        Assert.SkipUnless(TestSwitches.Provider is "vulkan" or "cuda" or "metal", "Benchmarks the Vulkan, CUDA or Metal provider; the provider under test is " + TestSwitches.Provider);
        Gpu.Require();
        Assert.SkipUnless(TestSwitches.BenchmarksEnabled, "set SHARPLIGHT_BENCH=1 to run benchmarks");
        GpuNeighbours.WarnIfShared();
    }

    private static CompiledModel Compile(ComputeGraph g, long maxTokens = 8) => CompiledModel.Compile(g, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = Gpu.Device! }],
        Compile = new CompileOptions { MaxTokens = maxTokens },
        DeviceReserveBytes = 0,
    });

    /// <summary>
    /// Runs the model repeatedly with profiling on; returns the GPU ms of one execution (per profile key the fastest run's time,
    /// summed over the keys) and the report.
    /// </summary>
    private static (double Ms, string Report) Profile(CompiledModel m, int n, int iters = 20)
    {
        var p = new RunParameters();
        p.Symbols["T"] = n;
        p.Scalars["n_past"] = 0;
        m.Run(p);   // warmup (pipelines)
        var seg = (IProfiledSegment)m.Segments[0];
        // Minimum over runs, not the average: the GPU is shared, so averages pick up other processes' work.
        double total = MinPerRun(seg, () => m.Run(p), iters).Values.Sum();
        return (total, seg.ProfileReport(12));
    }

    /// <summary>
    /// Runs <paramref name="run"/> <paramref name="iters"/> times with profiling on and returns, per profile key, the smallest
    /// per-run total (ms). A key can take several launches per run: launches of the same kind merge under one key, and on devices
    /// with a submission budget (RADV) a long launch is split into unequal pieces under its key, so the per-launch minimum times
    /// the launch count would report the smallest (remainder) piece times the number of pieces (#621).
    /// </summary>
    private static Dictionary<string, double> MinPerRun(IProfiledSegment seg, Action run, int iters)
    {
        seg.Profile = true;
        seg.ResetProfile();
        var best = new Dictionary<string, double>();
        var before = new Dictionary<string, double>();
        try
        {
            for (int i = 0; i < iters; i++)
            {
                run();
                foreach (var (key, v) in seg.ProfileData)
                {
                    double ms = v.Ms - before.GetValueOrDefault(key);
                    before[key] = v.Ms;
                    best[key] = best.TryGetValue(key, out double b) ? Math.Min(b, ms) : ms;
                }
            }
        }
        finally
        {
            seg.Profile = false;
        }

        return best;
    }

    private static void Feed(CompiledModel m, Value x, long n) => m.SetInput(x, MemoryMarshal.AsBytes(Rnd.F(n, 1).AsSpan()));

    private static void ConvBench(string label, int N, int C, int H, int W, int O, int k, int stride, int pad, int groups)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, C, H, W);
        var w = tg.RandW("w", DataType.F32, 0.1f, O, C / groups, k, k);
        var b = tg.RandW("b", DataType.F32, 0.1f, O);
        var y = tg.B.Emit1("Conv", [x, w, b], Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pad, pad, pad, pad }), ("groups", (long)groups)));
        tg.B.Output("y", y);
        using var m = Compile(tg.B.Build());
        Feed(m, x, (long)N * C * H * W);
        var (ms, rep) = Profile(m, N);
        long HO = y.Shape[2].Fixed;
        long WO = y.Shape[3].Fixed;
        double gflop = 2.0 * N * O * HO * WO * (C / groups) * k * k * 1e-9;
        Console.WriteLine($"BENCH {label,-44} {ms,8:F3} ms  {gflop / ms,8:F1} TFLOP/s  ({gflop:F3} GFLOP)");
    }

    /// <summary>
    /// Decode conv1d with an f32 / bf16 window (#2313): the multi-sequence CausalConv1d of Qwen3.8-27B's linear-attention layers (10,240
    /// channels, 4 taps, SiLU) at 64 one-row runs over 64 slots, the 64-row decode step's form, <c>SHARPLIGHT_BENCH_LAYERS</c> (48) of them
    /// in a chain. Prints the per-launch min and mean over <c>SHARPLIGHT_BENCH_ITERS</c> (default 2,000) back-to-back runs;
    /// SHARPLIGHT_BENCH_ROWS overrides the runs. Other models' windows (#2407): SHARPLIGHT_BENCH_CHANNELS, SHARPLIGHT_BENCH_TAPS and
    /// SHARPLIGHT_BENCH_ACT (<c>silu</c> / <c>none</c>), e.g. 8,448 x 4 for granite-4.0-h-small's Mamba-2 layers or 4,096 x 2 without
    /// activation for an RWKV token shift.
    /// </summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("bf16")]
    public void ConvDecodeState(string stateType)
    {
        RequireBenchVulkanOrCuda();
        int Channels = FeatureToggles.ReadInt("SHARPLIGHT_BENCH_CHANNELS") ?? 10240;
        int Taps = FeatureToggles.ReadInt("SHARPLIGHT_BENCH_TAPS") ?? 4;
        string activation = FeatureToggles.Read("SHARPLIGHT_BENCH_ACT") ?? "silu";
        int rows = FeatureToggles.ReadInt("SHARPLIGHT_BENCH_ROWS") ?? 64;
        int iters = FeatureToggles.ReadInt("SHARPLIGHT_BENCH_ITERS") ?? 2000;
        int layers = FeatureToggles.ReadInt("SHARPLIGHT_BENCH_LAYERS") ?? 48;
        var tg = new TG();
        var x = tg.InF("x", TG.T, Channels);
        var h = x;
        for (int l = 0; l < layers; l++)
        {
            // A stack as the step has (48 layers: ~0.6 GB of windows and rows, far past L2), so each launch streams from memory.
            var st = tg.State($"cs{l}", DataType.Get(stateType), StateKind.Recurrent, Taps - 1, Channels);
            h = tg.B.Emit("CausalConv1d", [h, tg.RandW($"cw{l}", DataType.F32, 1f, Channels, Taps), st], Attributes.From(("activation", activation)), writes: [st])[0];
        }

        tg.B.Output("y", h);
        var g = MultiSequence.Transform(tg.B.Build(), rows).Graph;
        Value In(string name) => g.Inputs.Single(v => v.Name == name);
        using var m = CompiledModel.Compile(g, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = rows, SymbolBounds = new Dictionary<string, long> { [WellKnown.RunSymbol] = rows } },
            DeviceReserveBytes = 0,
        });
        var seqRows = new int[rows * 4];
        var runs = new int[rows * 4];
        for (int r = 0; r < rows; r++)
        {
            seqRows[r * 4] = r;
            seqRows[r * 4 + 1] = 100;
            seqRows[r * 4 + 2] = 1;
            seqRows[r * 4 + 3] = r;
            runs[r * 4] = r;
            runs[r * 4 + 1] = r;
            runs[r * 4 + 2] = 1;
            runs[r * 4 + 3] = 100;
        }

        m.SetInput(In("x"), MemoryMarshal.AsBytes(Rnd.F((long)rows * Channels, 1).AsSpan()));
        m.SetInput(In(MultiSequence.RowsInput), MemoryMarshal.AsBytes(seqRows.AsSpan()));
        m.SetInput(In("sequence_runs"), MemoryMarshal.AsBytes(runs.AsSpan()));
        var p = new RunParameters();
        p.Symbols["T"] = rows;
        p.Symbols[WellKnown.RunSymbol] = rows;
        p.Scalars["n_past"] = 100;
        m.Run(p);
        var seg = (IProfiledSegment)m.Segments[0];
        seg.Profile = true;
        seg.ResetProfile();
        try
        {
            for (int i = 0; i < iters; i++)
            {
                m.Run(p);
            }
        }
        finally
        {
            seg.Profile = false;
        }

        foreach (var (key, v) in seg.ProfileData.Where(e => e.Key.Contains("conv1d", StringComparison.Ordinal)))
        {
            Console.WriteLine($"BENCH conv1d decode {rows} rows, {Channels} x {Taps} {activation}, {layers} layers, {stateType} window: {key}: min {v.MinMs * 1000:F2} us, mean {v.Ms / v.Count * 1000:F2} us ({v.Count} launches)");
        }
    }

    /// <summary>
    /// ModalScan prefill (#1864): Evo 1 7B's Hyena layer (C = 4096 channels, N = 8 poles) over 1k-32k prompt rows, the sequential scan per channel.
    /// </summary>
    [Fact]
    public void ModalScanPrefill()
    {
        RequireBenchVulkanOrCuda();
        const int C = 4096;
        const int N = 8;
        foreach (int rows in new[] { 1, 1024, 8192, 32768 })
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, C);
            var state = tg.State("ms", DataType.F32, StateKind.Recurrent, C, N, 2);
            tg.B.Output("y", tg.B.Emit("ModalScan", [x, tg.WF("poles", SsmTests.ModalPoles(C, N, 2), C, N, 2), tg.RandW("residues", DataType.F32, 0.5f, C, N, 2), state],
                null, writes: [state])[0]);
            using var m = Compile(tg.B.Build(), rows);
            Feed(m, x, (long)rows * C);
            var (ms, _) = Profile(m, rows, iters: 5);
            Console.WriteLine($"BENCH ModalScan C={C} N={N} T={rows,6} {ms,9:F3} ms  {ms * 1000 / rows,8:F3} µs/row");
        }
    }

    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("bf16")]
    [InlineData("q8_0")]
    [InlineData("q4_k")]
    [InlineData("q5_k")]
    [InlineData("q6_k")]
    [InlineData("iq4_xs")]
    [InlineData("iq4_nl")]
    [InlineData("q4_0")]
    [InlineData("f8e4m3_b128")]
    [InlineData("f8e4m3_b32")]
    [InlineData("f8e4m3")]
    [InlineData("mxfp4")]
    [InlineData("q4z_g32")]
    [InlineData("q4z_g128")]
    public void MatMulPrefill(string type)
    {
        RequireBenchVulkanOrCuda();
        if (TestSwitches.BenchmarkTypes is { } only && !only.Contains(type))
        {
            return;
        }

        int rows = TestSwitches.BenchmarkRows;
        var shapes = TestSwitches.BenchmarkShapes ?? [(5120, 17408), (17408, 5120), (5120, 6144), (4096, 14336), (14336, 4096), (4096, 4096)];
        foreach (var (K, N) in shapes)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            int copies = TestSwitches.BenchmarkWeightCopies;
            for (int c = 0; c < copies; c++)
            {
                var w = tg.RandW("w" + c, DataType.Get(type), 0.05f, N, K);
                if (TestSwitches.BenchmarkDual)
                {
                    var up = tg.RandW("u" + c, DataType.Get(type), 0.05f, N, K);
                    tg.B.Output("y" + c, tg.B.Mul(tg.B.Silu(tg.B.MatMul(x, w)), tg.B.MatMul(x, up)));
                }
                else
                {
                    tg.B.Output("y" + c, tg.B.MatMul(x, w));
                }
            }

            using var m = Compile(tg.B.Build(), rows);
            Feed(m, x, (long)rows * K);
            var (ms, rep) = Profile(m, rows, iters: TestSwitches.BenchmarkIterations);
            ms /= copies;
            if (TestSwitches.BenchmarkReports)
            {
                Console.WriteLine(rep);
            }
            double gflop = (TestSwitches.BenchmarkDual ? 4.0 : 2.0) * rows * K * N * 1e-9;
            Console.WriteLine($"BENCH matmul {type} T={rows} {K}->{N} {ms,8:F3} ms  {gflop / ms,8:F1} TFLOP/s");
        }
    }

    /// <summary>
    /// A routed expert block at prefill size (gate, up, activation, down on the same routing), with a skewed expert load like a
    /// real router's (a few experts get most rows, several none). Default shape: gpt-oss-20b (32 experts, 4 per token,
    /// 2880 → 2880). SHARPLIGHT_BENCH_MOE="E,S,K,N" overrides it, SHARPLIGHT_BENCH_ROWS the token count.
    /// </summary>
    [Theory]
    [InlineData("mxfp4")]
    [InlineData("q4_k")]
    [InlineData("q8_0")]
    public void MoePrefill(string type)
    {
        RequireBench();
        if (TestSwitches.BenchmarkTypes is { } only && !only.Contains(type))
        {
            return;
        }

        int rows = TestSwitches.BenchmarkRows;
        int[] shape = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_MOE")?.Split(',').Select(int.Parse).ToArray() ?? [32, 4, 2880, 2880];
        int E = shape[0];
        int S = shape[1];
        int K = shape[2];
        int N = shape[3];
        if (type.EndsWith("_k", StringComparison.Ordinal))
        {
            K = (K + 255) / 256 * 256;
            N = (N + 255) / 256 * 256;
        }

        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var dt = DataType.Get(type);
        var gate = tg.B.Emit1("MatMulId", [x, tg.RandW("gate", dt, 0.05f, E, N, K), ids]);
        var up = tg.B.Emit1("MatMulId", [x, tg.RandW("up", dt, 0.05f, E, N, K), ids]);
        var act = tg.B.Mul(tg.B.Silu(gate), up);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [act, tg.RandW("down", dt, 0.05f, E, K, N), ids]));
        using var m = Compile(tg.B.Build(), rows);
        Feed(m, x, (long)rows * K);

        // Expert popularity ~ 1 / (rank + 1): S distinct experts per token.
        var rng = new Random(5);
        double[] weight = [.. Enumerable.Range(0, E).Select(e => 1.0 / (e + 1))];
        var routing = new int[rows * S];
        for (int t = 0; t < rows; t++)
        {
            var chosen = new HashSet<int>();
            while (chosen.Count < S)
            {
                double r = rng.NextDouble() * weight.Sum();
                int e = 0;
                while (e < E - 1 && (r -= weight[e]) > 0)
                {
                    e++;
                }

                chosen.Add(e);
            }

            chosen.ToArray().CopyTo(routing, t * S);
        }

        m.SetInput(ids, MemoryMarshal.AsBytes(routing.AsSpan()));
        var (ms, rep) = Profile(m, rows, iters: TestSwitches.BenchmarkIterations);
        Console.WriteLine(rep);
        double gflop = 3 * 2.0 * rows * S * K * N * 1e-9;
        Console.WriteLine($"BENCH moe {type} T={rows} E={E} S={S} {K}->{N} {ms,8:F3} ms  {gflop / ms,8:F1} TFLOP/s (block, all launches)");
    }

    /// <summary>
    /// Routed expert blocks at serving step sizes (16-64 sequences): fused gate / up [K → 2N] and down [N → K] on the same routing,
    /// S distinct experts per token chosen uniformly (as a real router's mix over many sequences), SHARPLIGHT_BENCH_COPIES blocks
    /// with their own weights so the experts come from memory as in a model's step. Prints the GPU time per block and the weight
    /// bytes of the experts the routing touches per microsecond (the bandwidth the expert GEMMs reach). Default shape: gpt-oss-20b
    /// (32 experts, 4 per token, 2880 → 2 x 2880); SHARPLIGHT_BENCH_MOE="E,S,K,N" overrides it, SHARPLIGHT_BENCH_ROWS the sequences.
    /// </summary>
    [Theory]
    [InlineData("mxfp4")]
    [InlineData("q4_k")]
    public void MoeDecode(string type)
    {
        RequireBench();
        if (TestSwitches.BenchmarkTypes is { } only && !only.Contains(type))
        {
            return;
        }

        int rows = TestSwitches.BenchmarkRows;
        int[] shape = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_MOE")?.Split(',').Select(int.Parse).ToArray() ?? [32, 4, 2880, 2880];
        int E = shape[0];
        int S = shape[1];
        int K = shape[2];
        int N = shape[3];
        if (type.EndsWith("_k", StringComparison.Ordinal))
        {
            K = (K + 255) / 256 * 256;
            N = (N + 255) / 256 * 256;
        }

        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var dt = DataType.Get(type);
        int copies = TestSwitches.BenchmarkWeightCopies;
        for (int c = 0; c < copies; c++)
        {
            var gateUp = tg.B.Emit1("MatMulId", [x, tg.RandW("gate_up" + c, dt, 0.05f, E, 2 * N, K), ids]);
            var act = tg.B.Emit1("Slice", [gateUp], Attributes.From(("axis", 2L), ("start", 0L), ("length", (long)N)));
            tg.B.Output("y" + c, tg.B.Emit1("MatMulId", [tg.B.Silu(act), tg.RandW("down" + c, dt, 0.05f, E, K, N), ids]));
        }

        using var m = Compile(tg.B.Build(), rows);
        Feed(m, x, (long)rows * K);
        var rng = new Random(5);
        var routing = new int[rows * S];
        for (int t = 0; t < rows; t++)
        {
            int[] chosen = [.. Enumerable.Range(0, E).OrderBy(_ => rng.Next()).Take(S)];
            chosen.CopyTo(routing, t * S);
        }

        int touched = routing.Distinct().Count();
        m.SetInput(ids, MemoryMarshal.AsBytes(routing.AsSpan()));
        var (ms, rep) = Profile(m, rows, iters: TestSwitches.BenchmarkIterations);
        if (TestSwitches.BenchmarkReports)
        {
            Console.WriteLine(rep);
        }

        ms /= copies;
        double bytes = touched * (dt.ByteSize(K) * 2.0 * N + dt.ByteSize(N) * (double)K);
        Console.WriteLine($"BENCH moe-decode {type} T={rows} E={E} S={S} {K}->2x{N} experts {touched}: {ms * 1000,8:F1} us per block  {bytes / (ms * 1e6),7:F1} GB/s");
    }

    /// <summary>
    /// Prefill attention of an image prompt at gemma-3-4b-it's shapes (8 query / 4 KV heads, head size 256, f16 cache; global layers and
    /// the 1024-key sliding window): one pass of T rows from position 0 whose rows 5 .. 260 are an image (lookahead, #106), against the
    /// same pass without lookahead (A = 1, the plain causal kernels). Both providers (<c>SHARPLIGHT_TEST_PROVIDER=cuda</c>);
    /// <c>SHARPLIGHT_ATTN_LOOKAHEAD_FLASH=0</c> gives the per-(head, query) kernel the lookahead passes took before.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1024)]
    public void LookaheadAttention(int window)
    {
        Gpu.Require();
        Assert.SkipUnless(TestSwitches.BenchmarksEnabled, "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int hq = 8;
        const int hkv = 4;
        const int d = 256;
        const int maxRows = 2048;
        var tg = new TG();
        var q = tg.InF("q", TG.T, hq, d);
        var k = tg.InF("k", TG.T, hkv, d);
        var v = tg.InF("v", TG.T, hkv, d);
        var look = tg.B.Input("look", InputRole.AttentionLookahead, DataType.I32, new Shape(Dim.Sym(WellKnown.LookaheadSymbol)));
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
        tg.B.CacheWrite(kc, k);
        tg.B.CacheWrite(vc, v);
        tg.B.RuntimeScalar("n_past");
        var attrs = new List<(string, object)> { ("scale", 1f / 16), ("offset", "n_past"), ("lookahead", true) };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        tg.B.Output("o", tg.B.Emit1("CachedAttention", [q, kc, vc, look], Attributes.From([.. attrs])));
        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = maxRows, ContextLength = maxRows },
            DeviceReserveBytes = 0,
        });
        Feed(m, q, (long)maxRows * hq * d);
        Feed(m, k, (long)maxRows * hkv * d);
        Feed(m, v, (long)maxRows * hkv * d);
        var segment = m.Segments[0];
        foreach (int rows in new[] { 266, 1024, 2048 })
        {
            foreach (bool image in new[] { true, false })
            {
                var entries = new int[image ? rows : 1];
                for (int i = 0; image && i < 256; i++)
                {
                    entries[5 + i] = 255 - i;
                }

                m.SetInput(look, MemoryMarshal.AsBytes(entries.AsSpan()));
                var p = new RunParameters();
                p.Symbols["T"] = rows;
                p.Symbols[WellKnown.LookaheadSymbol] = entries.Length;
                p.Scalars["n_past"] = 0;
                m.Run(p);
                var (data, report) = ProfileRuns(segment, () => m.Run(p), 20);
                double us = data.Where(e => e.Key.StartsWith("attention", StringComparison.Ordinal)).Sum(e => e.Value.MinMs) * 1e3;
                Console.WriteLine($"BENCH gemma-3-4b attention window={window} T={rows} {(image ? "image rows 5..260" : "causal (A = 1)")}: {us,9:F1} us "
                    + $"(sum of kernel minima)\n{report}");
            }
        }
    }

    /// <summary>Runs <paramref name="run"/> <paramref name="iters"/> times with per-dispatch profiling on a Vulkan or CUDA segment.</summary>
    private static (Dictionary<string, (double Ms, int Count, double MinMs)> Data, string Report) ProfileRuns(object segment, Action run, int iters)
    {
        switch (segment)
        {
            case VulkanSegment vk:
                vk.Profile = true;
                vk.ResetProfile();
                for (int i = 0; i < iters; i++)
                {
                    run();
                }

                vk.Profile = false;
                return (new(vk.ProfileData), vk.ProfileReport(4));
            case Sharplight.Cuda.CudaSegment cuda:
                cuda.Profile = true;
                cuda.ResetProfile();
                for (int i = 0; i < iters; i++)
                {
                    run();
                }

                cuda.Profile = false;
                return (new(cuda.ProfileData), cuda.ProfileReport(4));
            default:
                throw new NotSupportedException(segment.GetType().Name);
        }
    }

    /// <summary>
    /// Absorbed multi-head latent attention (one [latent | rope] cache row per token, values = the latent prefix): decode rows and
    /// prefill chunks at several context depths, for DeepSeek-V2-Lite (16 heads, 576 / 512) and MiniCPM3-4B (40 heads, 288 / 256).
    /// </summary>
    [Theory]
    [InlineData(16, 576, 512, "f16")]
    [InlineData(40, 288, 256, "f16")]
    [InlineData(16, 576, 512, "q8_0")]
    [InlineData(16, 576, 512, "q4_0")]
    [InlineData(40, 288, 256, "q8_0")]
    public void LatentAttention(int heads, int D, int valueDims, string cacheType)
    {
        RequireBench();
        const long ctx = 8192;
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, D);
        var k = tg.InF("k", TG.T, 1, D);
        var cache = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 1, D);
        tg.B.CacheWrite(cache, k);
        tg.B.RuntimeScalar("n_past");
        var attrs = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("v_dims", (long)valueDims));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [q, cache, cache], attrs));
        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = 512, ContextLength = ctx },
            DeviceReserveBytes = 0,
        });
        Feed(m, q, 512L * heads * D);
        Feed(m, k, 512L * D);
        // Fill the whole cache with written rows (realistic score ranges instead of uninitialized memory).
        for (long past = 0; past < ctx; past += 512)
        {
            var fill = new RunParameters();
            fill.Symbols["T"] = 512;
            fill.Scalars["n_past"] = past;
            m.Run(fill);
        }

        var seg = (VulkanSegment)m.Segments[0];
        foreach (var (rows, past) in new[] { (1, 0), (1, 512), (1, 4096), (4, 4096), (512, 0), (512, 1536), (512, 3584) })
        {
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            p.Scalars["n_past"] = past;
            m.Run(p);
            seg.Profile = true;
            seg.ResetProfile();
            for (int i = 0; i < 20; i++)
            {
                m.Run(p);
            }

            seg.Profile = false;
            var attention = seg.ProfileData.Where(e => e.Key.StartsWith("attention", StringComparison.Ordinal)).ToList();
            double minUs = attention.Sum(e => e.Value.MinMs) * 1e3;
            Console.WriteLine($"BENCH latent attention H={heads} D={D}/{valueDims} T={rows} past={past}: {minUs,8:F1} us (sum of kernel minima)\n{seg.ProfileReport(4)}");
        }
    }

    /// <summary>
    /// Bidirectional f32 attention without matrix units (the <c>fes</c> kernel; <c>SHARPLIGHT_ATTN_FES=0</c> returns to the
    /// per-(head, query) kernel): the head sizes of the one, two and four lane forms at encoder lengths.
    /// </summary>
    [Theory]
    [InlineData(12, 64, 197)]
    [InlineData(8, 128, 197)]
    [InlineData(8, 128, 512)]
    [InlineData(8, 128, 1500)]
    [InlineData(8, 96, 512)]
    [InlineData(4, 256, 197)]
    [InlineData(4, 256, 1500)]
    public void EncoderAttentionWithoutMatrixUnits(int heads, int d, int rows)
    {
        RequireBenchVulkanOrCuda();
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, d);
        var k = tg.InF("k", TG.T, heads, d);
        var v = tg.InF("v", TG.T, heads, d);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(d)))));
        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions
            {
                MaxTokens = rows,
                DisabledFeatures = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixWorkgroup },
            },
            DeviceReserveBytes = 0,
        });
        Feed(m, q, (long)rows * heads * d);
        Feed(m, k, (long)rows * heads * d);
        Feed(m, v, (long)rows * heads * d);
        // The GPU idles during the compile: an untimed half second brings the clocks up before the minima are taken.
        var warm = System.Diagnostics.Stopwatch.StartNew();
        while (warm.ElapsedMilliseconds < 500)
        {
            Profile(m, rows);
        }

        var (ms, rep) = Profile(m, rows, 200);
        Console.WriteLine($"BENCH encoder attention H={heads} D={d} T={rows} {Gpu.Device!.Info.Name}: {ms,9:F3} ms\n{rep}");
    }

    /// <summary>
    /// Activation x activation products (bmm, #464): the f32 SIMT kernel (split-f16 GEMMs off) against the per-call split-f16 GEMM
    /// (strict) and its single-product form (fast precision); A transposed as in RAFT's correlation volume. The split form only
    /// runs where the lowering's size gate admits the shape (the launch names say which ran).
    /// </summary>
    [Theory]
    [InlineData(7800, 256, 7800)]
    [InlineData(4096, 256, 4096)]
    [InlineData(4096, 64, 4096)]
    [InlineData(2048, 256, 2048)]
    [InlineData(2048, 64, 2048)]
    [InlineData(1024, 256, 1024)]
    [InlineData(1024, 64, 1024)]
    [InlineData(512, 256, 512)]
    [InlineData(512, 64, 512)]
    [InlineData(256, 256, 256)]
    [InlineData(256, 64, 256)]
    [InlineData(197, 64, 197)]
    [InlineData(4096, 64, 256)]
    [InlineData(4096, 512, 64)]
    [InlineData(1024, 128, 1024)]
    [InlineData(512, 512, 512)]
    [InlineData(2048, 64, 1024)]
    [InlineData(8192, 256, 64)]
    [InlineData(64, 256, 8192)]
    [InlineData(4096, 256, 64)]
    [InlineData(64, 256, 4096)]
    [InlineData(2048, 64, 512)]
    [InlineData(4096, 256, 256)]
    [InlineData(2048, 128, 1024)]
    [InlineData(4096, 64, 1024)]
    [InlineData(512, 512, 1024)]
    [InlineData(512, 1024, 512)]
    [InlineData(16384, 256, 64)]
    [InlineData(8192, 512, 64)]
    [InlineData(2048, 128, 2048)]
    [InlineData(4096, 64, 2048)]
    [InlineData(1024, 512, 1024)]
    [InlineData(8192, 1024, 64)]
    [InlineData(16384, 512, 64)]
    [InlineData(4096, 512, 256)]
    [InlineData(64, 512, 8192)]
    [InlineData(64, 1024, 8192)]
    [InlineData(4096, 1024, 64)]
    [InlineData(8192, 512, 128)]
    [InlineData(8192, 1024, 128)]
    [InlineData(16384, 512, 128)]
    [InlineData(8192, 2048, 64)]
    public void Bmm(int rows, int k, int columns)
    {
        // Every provider: Metal (SHARPLIGHT_TEST_PROVIDER=metal) runs the 8x8-fragment form (#1000), by default only under fast precision.
        Gpu.Require();
        Assert.SkipUnless(TestSwitches.BenchmarksEnabled, "set SHARPLIGHT_BENCH=1 to run benchmarks");
        foreach (var (name, precision, split) in new[] { ("simt", MatrixPrecision.Strict, false), ("strict", MatrixPrecision.Strict, true), ("fast", MatrixPrecision.Fast, true) })
        {
            var tg = new TG();
            var a = tg.InF("a", 1, k, rows);
            var b = tg.InF("b", 1, k, columns);
            tg.B.Output("y", tg.B.Emit1("BatchMatMul", [a, b], Attributes.From(("trans_a", true), ("alpha", 0.0625f))));
            using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = Gpu.Device! }],
                Compile = new CompileOptions { MaxTokens = 1, MatrixPrecision = precision, SplitHalfMatMul = split },
                DeviceReserveBytes = 0,
            });
            Feed(m, a, (long)k * rows);
            Feed(m, b, (long)k * columns);
            var warm = System.Diagnostics.Stopwatch.StartNew();
            while (warm.ElapsedMilliseconds < 500)
            {
                Profile(m, 1);
            }

            var (ms, rep) = Profile(m, 1, 50);
            // Unprofiled: the two split passes overlap; includes the copies of the inputs / outputs, the same for every form.
            var p = new RunParameters();
            p.Symbols["T"] = 1;
            p.Scalars["n_past"] = 0;
            double run = double.MaxValue;
            for (int i = 0; i < 100; i++)
            {
                m.Run(p);
                run = Math.Min(run, m.LastRunTimings.GpuMs);
            }

            double tflop = 2.0 * rows * columns * k * 1e-12;
            Console.WriteLine($"BENCH bmm {rows}x{k}x{columns} {name,-6} {ms * 1000,9:F1} us {tflop / (ms * 1e-3),7:F1} TFLOP/s, whole run {run * 1000:F1} us\n{rep}");
        }
    }

    /// <summary>
    /// Generated elementwise kernels with four elements per thread (#2818, #2889; A/B with <c>SHARPLIGHT_ELEMENTWISE_VEC4=0</c>): the
    /// Qwen4-35B-A3B hyper-connection injection x + y · inject ([T, 4, 2048] f32, x dense, y broadcast over the streams, inject along the
    /// last axis) and a [T, 8192] f32 chain sigmoid(a · b) + c of three dense activations. The inputs are concatenations and the outputs
    /// are read by one, so every operand lives in the activation arena (the <c>float4</c> form). Prints the GPU µs (min over runs) of
    /// the two elementwise launches and their bandwidth; every provider (<c>SHARPLIGHT_TEST_PROVIDER</c>).
    /// </summary>
    [Theory]
    [InlineData(512)]
    [InlineData(2048)]
    public void ElementwiseVector(int rows)
    {
        Gpu.Require();
        Assert.SkipUnless(TestSwitches.BenchmarksEnabled, "set SHARPLIGHT_BENCH=1 to run benchmarks");
        GpuNeighbours.WarnIfShared();
        const int H = 2048;
        const int Wide = 8192;
        var tg = new TG();
        var b = tg.B;
        var xa = tg.InF("xa", TG.T, 2, H);
        var xb = tg.InF("xb", TG.T, 2, H);
        var y = tg.InF("y", TG.T, 1, H);
        var inject = tg.InF("inject", TG.T, 4, 1);
        var x = b.Concat(1, xa, xb);
        var streams = b.Add(x, b.Mul(y, inject));
        b.Output("streams", b.Concat(1, streams, xa));
        var aa = tg.InF("aa", TG.T, Wide / 2);
        var ab = tg.InF("ab", TG.T, Wide / 2);
        var ba = tg.InF("ba", TG.T, Wide / 2);
        var bb = tg.InF("bb", TG.T, Wide / 2);
        var ca = tg.InF("ca", TG.T, Wide / 2);
        var cb = tg.InF("cb", TG.T, Wide / 2);
        var chain = b.Add(b.Sigmoid(b.Mul(b.Concat(1, aa, ab), b.Concat(1, ba, bb))), b.Concat(1, ca, cb));
        b.Output("chain", b.Concat(1, chain, aa));
        using var m = Compile(b.Build(), rows);
        foreach (var (v, n) in new[] { (xa, 2L * H), (xb, 2L * H), (y, (long)H), (inject, 4L), (aa, Wide / 2L), (ab, Wide / 2L), (ba, Wide / 2L), (bb, Wide / 2L), (ca, Wide / 2L), (cb, Wide / 2L) })
        {
            Feed(m, v, n * rows);
        }

        var p = new RunParameters();
        p.Symbols["T"] = rows;
        p.Scalars["n_past"] = 0;
        m.Run(p);
        var seg = (IProfiledSegment)m.Segments[0];
        var warm = System.Diagnostics.Stopwatch.StartNew();
        while (warm.ElapsedMilliseconds < 500)
        {
            m.Run(p);
        }

        var best = MinPerRun(seg, () => m.Run(p), 100);
        foreach (var (key, ms) in best.Where(e => !e.Key.Contains("Concat", StringComparison.Ordinal)).OrderByDescending(e => e.Value))
        {
            Console.WriteLine($"BENCH elementwise T={rows} vec4={Sharplight.Shaders.DiagnosticSwitches.ElementwiseVector?.ToString() ?? "default"} {key,-50} {ms * 1000,8:F1} us");
        }

        Console.WriteLine($"  injection {3.0 * rows * 4 * H * 4 / 1e6:F1} MB, chain {4.0 * rows * Wide * 4 / 1e6:F1} MB moved\n{seg.ProfileReport(12)}");
    }

    /// <summary>
    /// f32 SIMT bmm over a K sweep (#1687): <c>MatMul(Mul(a, a), constant [columns, K])</c>, the log-mel graph's filter-bank product
    /// (#1651; NeMo: rows 2048, columns 128, K 514). K not a multiple of 16 keeps it off the f32 GEMM. Prints the GPU µs per K (min
    /// over runs, the fused Mul included) and the bmm launches; no step between 31 and 32 K blocks (K 482 → 498).
    /// </summary>
    [Theory]
    [InlineData(2048, 128)]
    [InlineData(2048, 80)]
    [InlineData(512, 512)]
    public void BmmKSweep(int rows, int columns)
    {
        RequireBench();
        foreach (int k in new[] { 66, 130, 258, 386, 402, 418, 434, 450, 466, 482, 498, 506, 514, 530, 642, 770, 1026, 2050, 4098 })
        {
            // The log-mel graph's form (#1651): MatMul of a computed activation with a constant [columns, K] filter bank.
            var tg = new TG();
            var a = tg.InF("a", rows, k);
            var filters = new float[columns * k];
            for (int i = 0; i < filters.Length; i++)
            {
                filters[i] = (i * 7919 % 1000) * 1e-3f;
            }

            var b = tg.B.Constant("filters", DataType.F32, new Shape(columns, k), MemoryMarshal.AsBytes(filters.AsSpan()).ToArray());
            tg.B.Output("y", tg.B.MatMul(tg.B.Mul(a, a), b));
            using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = Gpu.Device! }],
                Compile = new CompileOptions { MaxTokens = 1, MatrixPrecision = MatrixPrecision.Strict },
                DeviceReserveBytes = 0,
            });
            Feed(m, a, (long)k * rows);
            var warm = System.Diagnostics.Stopwatch.StartNew();
            while (warm.ElapsedMilliseconds < 300)
            {
                Profile(m, 1);
            }

            var (ms, rep) = Profile(m, 1, 100);
            string kernels = string.Join(" + ", rep.Split('\n').Where(l => l.Contains("bmm", StringComparison.Ordinal)).Select(l => l.Trim()));
            Console.WriteLine($"BENCH bmm-k {rows}x{k}x{columns} {ms * 1000,8:F1} us | {kernels}");
        }
    }

    /// <summary>
    /// Dense Conv1d shapes of the speech / audio models (#951): GPU time of the whole layer. The im2col + GEMM form runs from
    /// <c>Conv1dGemmDefaultMinRows</c> output rows (fewer for wide weights, #985 / #1045: the threshold-region rows); run once more with
    /// <c>SHARPLIGHT_CONV1D_GEMM_MIN_ROWS=0</c> for the direct kernel.
    /// </summary>
    [Theory]
    [InlineData("whisper-large conv0", 128, 1280, 3, 1, 1, 3000, "f16")]
    [InlineData("whisper-large conv1", 1280, 1280, 3, 2, 1, 3000, "f16")]
    [InlineData("whisper-tiny conv1", 384, 384, 3, 2, 1, 3000, "f16")]
    [InlineData("whisper-large conv1 f32", 1280, 1280, 3, 2, 1, 3000, "f32")]
    [InlineData("wav2vec2 fe 1 s", 512, 512, 3, 2, 1, 3199, "f32")]
    [InlineData("wav2vec2 fe 1 s, late", 512, 512, 3, 2, 1, 399, "f32")]
    [InlineData("wav2vec2 fe 1 s, k2", 512, 512, 2, 2, 1, 99, "f32")]
    [InlineData("moonshine-tiny conv2 10 s", 288, 576, 7, 3, 1, 2500, "f32")]
    [InlineData("moonshine-tiny conv3 10 s", 576, 288, 3, 2, 1, 833, "f32")]
    [InlineData("codec 32ch k7 1 s", 32, 32, 7, 1, 1, 24000, "f32")]
    [InlineData("codec 32ch k3 d9 1 s", 32, 32, 3, 1, 9, 24000, "f32")]
    [InlineData("codec 64ch k7 1 s", 64, 64, 7, 1, 1, 44100, "f32")]
    [InlineData("codec 64->128 k4 s2", 64, 128, 4, 2, 1, 44100, "f32")]
    [InlineData("codec 512ch k3 d1", 512, 512, 3, 1, 1, 1000, "f32")]
    [InlineData("1280ch k3, 1 row", 1280, 1280, 3, 1, 1, 1, "f32")]
    [InlineData("1280ch k3, 4 rows", 1280, 1280, 3, 1, 1, 4, "f32")]
    [InlineData("1280ch k3, 8 rows", 1280, 1280, 3, 1, 1, 8, "f32")]
    [InlineData("1280ch k3, 16 rows", 1280, 1280, 3, 1, 1, 16, "f32")]
    [InlineData("1280ch k3, 32 rows", 1280, 1280, 3, 1, 1, 32, "f32")]
    [InlineData("1280ch k3, 64 rows", 1280, 1280, 3, 1, 1, 64, "f32")]
    [InlineData("256ch k3, 4 rows", 256, 256, 3, 1, 1, 4, "f32")]
    [InlineData("256ch k3, 8 rows", 256, 256, 3, 1, 1, 8, "f32")]
    [InlineData("256ch k3, 16 rows", 256, 256, 3, 1, 1, 16, "f32")]
    [InlineData("256ch k3, 64 rows", 256, 256, 3, 1, 1, 64, "f32")]
    [InlineData("32->32 k3, 4 rows", 32, 32, 3, 1, 1, 4, "f32")]
    [InlineData("32->32 k3, 16 rows", 32, 32, 3, 1, 1, 16, "f32")]
    [InlineData("32->32 k3, 256 rows", 32, 32, 3, 1, 1, 256, "f32")]
    [InlineData("512->1024 k1, 100 rows", 512, 1024, 1, 1, 1, 100, "f32")]
    [InlineData("32->64 k3, 2 rows", 32, 64, 3, 1, 1, 2, "f32")]
    [InlineData("32->64 k3, 4 rows", 32, 64, 3, 1, 1, 4, "f32")]
    [InlineData("32->64 k3, 8 rows", 32, 64, 3, 1, 1, 8, "f32")]
    [InlineData("32->64 k3, 12 rows", 32, 64, 3, 1, 1, 12, "f32")]
    [InlineData("64->64 k3, 2 rows", 64, 64, 3, 1, 1, 2, "f32")]
    [InlineData("64->64 k3, 4 rows", 64, 64, 3, 1, 1, 4, "f32")]
    [InlineData("64->64 k3, 8 rows", 64, 64, 3, 1, 1, 8, "f32")]
    [InlineData("64->64 k3, 12 rows", 64, 64, 3, 1, 1, 12, "f32")]
    [InlineData("64->128 k3, 2 rows", 64, 128, 3, 1, 1, 2, "f32")]
    [InlineData("64->128 k3, 4 rows", 64, 128, 3, 1, 1, 4, "f32")]
    [InlineData("64->128 k3, 8 rows", 64, 128, 3, 1, 1, 8, "f32")]
    [InlineData("64->128 k3, 12 rows", 64, 128, 3, 1, 1, 12, "f32")]
    [InlineData("64->64 k7, 2 rows", 64, 64, 7, 1, 1, 2, "f32")]
    [InlineData("128->128 k3, 2 rows", 128, 128, 3, 1, 1, 2, "f32")]
    [InlineData("64->64 k7, 1 rows", 64, 64, 7, 1, 1, 1, "f32")]
    [InlineData("64->64 k7, 4 rows", 64, 64, 7, 1, 1, 4, "f32")]
    [InlineData("64->64 k7, 8 rows", 64, 64, 7, 1, 1, 8, "f32")]
    [InlineData("64->64 k7, 12 rows", 64, 64, 7, 1, 1, 12, "f32")]
    [InlineData("64->64 k7, 16 rows", 64, 64, 7, 1, 1, 16, "f32")]
    [InlineData("96->96 k7, 1 rows", 96, 96, 7, 1, 1, 1, "f32")]
    [InlineData("96->96 k7, 4 rows", 96, 96, 7, 1, 1, 4, "f32")]
    [InlineData("96->96 k7, 8 rows", 96, 96, 7, 1, 1, 8, "f32")]
    [InlineData("96->96 k7, 12 rows", 96, 96, 7, 1, 1, 12, "f32")]
    [InlineData("96->96 k7, 16 rows", 96, 96, 7, 1, 1, 16, "f32")]
    [InlineData("128->128 k3, 1 rows", 128, 128, 3, 1, 1, 1, "f32")]
    [InlineData("128->128 k3, 4 rows", 128, 128, 3, 1, 1, 4, "f32")]
    [InlineData("128->128 k3, 8 rows", 128, 128, 3, 1, 1, 8, "f32")]
    [InlineData("128->128 k3, 12 rows", 128, 128, 3, 1, 1, 12, "f32")]
    [InlineData("128->128 k3, 16 rows", 128, 128, 3, 1, 1, 16, "f32")]
    [InlineData("128->128 k4, 1 rows", 128, 128, 4, 1, 1, 2, "f32")]
    [InlineData("128->128 k4, 4 rows", 128, 128, 4, 1, 1, 5, "f32")]
    [InlineData("128->128 k4, 8 rows", 128, 128, 4, 1, 1, 9, "f32")]
    [InlineData("128->128 k4, 12 rows", 128, 128, 4, 1, 1, 13, "f32")]
    [InlineData("128->128 k4, 16 rows", 128, 128, 4, 1, 1, 17, "f32")]
    [InlineData("128->256 k4, 1 rows", 128, 256, 4, 1, 1, 2, "f32")]
    [InlineData("128->256 k4, 4 rows", 128, 256, 4, 1, 1, 5, "f32")]
    [InlineData("128->256 k4, 8 rows", 128, 256, 4, 1, 1, 9, "f32")]
    [InlineData("128->256 k4, 12 rows", 128, 256, 4, 1, 1, 13, "f32")]
    [InlineData("128->256 k4, 16 rows", 128, 256, 4, 1, 1, 17, "f32")]
    [InlineData("256->256 k3, 1 rows", 256, 256, 3, 1, 1, 1, "f32")]
    [InlineData("256->256 k3, 4 rows", 256, 256, 3, 1, 1, 4, "f32")]
    [InlineData("256->256 k3, 8 rows", 256, 256, 3, 1, 1, 8, "f32")]
    [InlineData("256->256 k3, 12 rows", 256, 256, 3, 1, 1, 12, "f32")]
    [InlineData("256->256 k3, 16 rows", 256, 256, 3, 1, 1, 16, "f32")]
    [InlineData("512->512 k3, 1 rows", 512, 512, 3, 1, 1, 1, "f32")]
    [InlineData("512->512 k3, 4 rows", 512, 512, 3, 1, 1, 4, "f32")]
    [InlineData("512->512 k3, 8 rows", 512, 512, 3, 1, 1, 8, "f32")]
    [InlineData("512->512 k3, 12 rows", 512, 512, 3, 1, 1, 12, "f32")]
    [InlineData("512->512 k3, 16 rows", 512, 512, 3, 1, 1, 16, "f32")]
    [InlineData("1280ch k3, 1 rows f16", 1280, 1280, 3, 1, 1, 1, "f16")]
    [InlineData("1280ch k3, 12 rows f16", 1280, 1280, 3, 1, 1, 12, "f16")]
    [InlineData("1280ch k3, 12 rows", 1280, 1280, 3, 1, 1, 12, "f32")]
    public void Conv1dForms(string label, int channels, int outputs, int taps, int stride, int dilation, int rows, string wtype)
    {
        RequireBenchVulkanOrCuda();
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels);
        var w = tg.RandW("w", DataType.Get(wtype), 0.1f, outputs, channels, taps);
        var b = tg.RandW("b", DataType.F32, 0.1f, outputs);
        long pad = (taps - 1) * dilation / 2;
        var y = tg.B.Emit1("Conv1d", [x, w, b], Attributes.From(("stride", (long)stride), ("pad_left", pad), ("pad_right", pad), ("dilation", (long)dilation)));
        tg.B.Output("y", y);
        using var m = Compile(tg.B.Build(), rows);
        Feed(m, x, (long)rows * channels);
        // #1046: the whole execution's GPU time (launches back to back, fastest of 50) after 300 ms of back-to-back runs. Without the warmup
        // an Apple GPU times microsecond layers at an idle clock (M6: 128 -> 128 k3 at 1 row 16 vs 5 us) that depends on the previous case,
        // and the profile below times each launch in its own command buffer, which overstates multi-launch forms at few rows.
        var p = new RunParameters();
        p.Symbols["T"] = rows;
        p.Scalars["n_past"] = 0;
        var seg = (IProfiledSegment)m.Segments[0];
        var warm = System.Diagnostics.Stopwatch.StartNew();
        while (warm.ElapsedMilliseconds < 300)
        {
            m.Run(p);
        }

        double runMs = double.MaxValue;
        for (int i = 0; i < 50; i++)
        {
            m.Run(p);
            runMs = Math.Min(runMs, seg.LastGpuMs);
        }

        var (ms, rep) = Profile(m, rows);
        long outRows = (rows + 2 * pad - dilation * (taps - 1) - 1) / stride + 1;
        double gflop = 2.0 * outRows * outputs * channels * taps * 1e-9;
        string form = Environment.GetEnvironmentVariable("SHARPLIGHT_CONV1D_GEMM_MIN_ROWS") switch { "0" => "direct", null => "default", var v => "gemm>=" + v };
        Console.WriteLine($"BENCH conv1d {TestSwitches.Provider} {form,-7} {label,-28} {channels}->{outputs} k{taps} s{stride} d{dilation} {outRows} rows {wtype}: "
            + $"run {runMs * 1000,9:F1} us {gflop / runMs,7:F2} TFLOP/s, profile {ms * 1000,9:F1} us\n{rep}");
    }

    /// <summary>
    /// Dense Conv1d at few output rows as a model runs it (#1046): 256 (fewer for big weights) dependent same-length layers in one execution, alternating
    /// <paramref name="channels"/> → <paramref name="outputs"/> and back (one weight product, outputs · channels · taps), stride 1. Reports
    /// the GPU time per layer (whole execution's GPU time / layers, fastest of 50 after 300 ms of back-to-back runs). Unlike
    /// <see cref="Conv1dForms"/>'s single layer this keeps the GPU busy for milliseconds, so on Metal the timings do not depend on the clock
    /// the GPU idles at between microsecond executions, and the forms' extra launches cost what they cost inside a pass. Compare the forms with
    /// <c>SHARPLIGHT_CONV1D_GEMM_MIN_ROWS</c> (0 = direct kernel, 16 = #939's bound).
    /// </summary>
    [Theory]
    [InlineData(32, 32, 3, 1, "f32")]
    [InlineData(32, 32, 3, 2, "f32")]
    [InlineData(32, 32, 3, 4, "f32")]
    [InlineData(32, 32, 3, 8, "f32")]
    [InlineData(32, 32, 3, 12, "f32")]
    [InlineData(32, 32, 3, 16, "f32")]
    [InlineData(32, 64, 3, 1, "f32")]
    [InlineData(32, 64, 3, 2, "f32")]
    [InlineData(32, 64, 3, 4, "f32")]
    [InlineData(32, 64, 3, 8, "f32")]
    [InlineData(32, 64, 3, 12, "f32")]
    [InlineData(32, 64, 3, 16, "f32")]
    [InlineData(64, 64, 3, 1, "f32")]
    [InlineData(64, 64, 3, 2, "f32")]
    [InlineData(64, 64, 3, 4, "f32")]
    [InlineData(64, 64, 3, 8, "f32")]
    [InlineData(64, 64, 3, 12, "f32")]
    [InlineData(64, 64, 3, 16, "f32")]
    [InlineData(64, 128, 3, 1, "f32")]
    [InlineData(64, 128, 3, 2, "f32")]
    [InlineData(64, 128, 3, 4, "f32")]
    [InlineData(64, 128, 3, 8, "f32")]
    [InlineData(64, 128, 3, 12, "f32")]
    [InlineData(64, 128, 3, 16, "f32")]
    [InlineData(64, 64, 7, 1, "f32")]
    [InlineData(64, 64, 7, 2, "f32")]
    [InlineData(64, 64, 7, 4, "f32")]
    [InlineData(64, 64, 7, 8, "f32")]
    [InlineData(64, 64, 7, 12, "f32")]
    [InlineData(64, 64, 7, 16, "f32")]
    [InlineData(128, 128, 3, 1, "f32")]
    [InlineData(128, 128, 3, 2, "f32")]
    [InlineData(128, 128, 3, 4, "f32")]
    [InlineData(128, 128, 3, 8, "f32")]
    [InlineData(128, 128, 3, 12, "f32")]
    [InlineData(128, 128, 3, 16, "f32")]
    [InlineData(96, 96, 7, 1, "f32")]
    [InlineData(96, 96, 7, 2, "f32")]
    [InlineData(96, 96, 7, 4, "f32")]
    [InlineData(96, 96, 7, 8, "f32")]
    [InlineData(96, 96, 7, 12, "f32")]
    [InlineData(96, 96, 7, 16, "f32")]
    [InlineData(128, 128, 4, 1, "f32")]
    [InlineData(128, 128, 4, 2, "f32")]
    [InlineData(128, 128, 4, 4, "f32")]
    [InlineData(128, 128, 4, 8, "f32")]
    [InlineData(128, 128, 4, 12, "f32")]
    [InlineData(128, 128, 4, 16, "f32")]
    [InlineData(128, 256, 4, 1, "f32")]
    [InlineData(128, 256, 4, 2, "f32")]
    [InlineData(128, 256, 4, 4, "f32")]
    [InlineData(128, 256, 4, 8, "f32")]
    [InlineData(128, 256, 4, 12, "f32")]
    [InlineData(128, 256, 4, 16, "f32")]
    [InlineData(256, 256, 3, 1, "f32")]
    [InlineData(256, 256, 3, 2, "f32")]
    [InlineData(256, 256, 3, 4, "f32")]
    [InlineData(256, 256, 3, 8, "f32")]
    [InlineData(256, 256, 3, 12, "f32")]
    [InlineData(256, 256, 3, 16, "f32")]
    [InlineData(512, 512, 3, 1, "f32")]
    [InlineData(512, 512, 3, 2, "f32")]
    [InlineData(512, 512, 3, 4, "f32")]
    [InlineData(512, 512, 3, 8, "f32")]
    [InlineData(512, 512, 3, 12, "f32")]
    [InlineData(512, 512, 3, 16, "f32")]
    [InlineData(1280, 1280, 3, 1, "f32")]
    [InlineData(1280, 1280, 3, 2, "f32")]
    [InlineData(1280, 1280, 3, 4, "f32")]
    [InlineData(1280, 1280, 3, 8, "f32")]
    [InlineData(1280, 1280, 3, 12, "f32")]
    [InlineData(1280, 1280, 3, 16, "f32")]
    [InlineData(1280, 1280, 3, 1, "f16")]
    [InlineData(1280, 1280, 3, 2, "f16")]
    [InlineData(1280, 1280, 3, 4, "f16")]
    [InlineData(1280, 1280, 3, 8, "f16")]
    [InlineData(1280, 1280, 3, 12, "f16")]
    [InlineData(1280, 1280, 3, 16, "f16")]
    [InlineData(64, 64, 3, 3, "f32")]
    [InlineData(64, 128, 3, 3, "f32")]
    [InlineData(64, 64, 7, 3, "f32")]
    [InlineData(128, 128, 3, 3, "f32")]
    [InlineData(96, 96, 7, 3, "f32")]
    [InlineData(128, 128, 4, 3, "f32")]
    [InlineData(128, 256, 4, 3, "f32")]
    [InlineData(128, 128, 2, 1, "f32")]
    [InlineData(128, 128, 2, 2, "f32")]
    [InlineData(128, 128, 2, 3, "f32")]
    [InlineData(128, 128, 2, 4, "f32")]
    [InlineData(128, 128, 2, 8, "f32")]
    [InlineData(32, 32, 3, 24, "f32")]
    [InlineData(32, 32, 3, 32, "f32")]
    [InlineData(32, 32, 3, 48, "f32")]
    [InlineData(32, 32, 3, 64, "f32")]
    [InlineData(32, 32, 3, 128, "f32")]
    [InlineData(32, 32, 3, 256, "f32")]
    [InlineData(32, 64, 3, 24, "f32")]
    [InlineData(32, 64, 3, 32, "f32")]
    [InlineData(32, 64, 3, 48, "f32")]
    [InlineData(32, 64, 3, 64, "f32")]
    [InlineData(32, 64, 3, 128, "f32")]
    [InlineData(32, 64, 3, 256, "f32")]
    [InlineData(32, 32, 3, 96, "f32")]
    [InlineData(32, 64, 3, 96, "f32")]
    [InlineData(64, 64, 3, 24, "f32")]
    [InlineData(64, 64, 3, 32, "f32")]
    [InlineData(64, 64, 3, 48, "f32")]
    [InlineData(64, 64, 3, 64, "f32")]
    [InlineData(64, 64, 3, 96, "f32")]
    [InlineData(64, 64, 3, 128, "f32")]
    [InlineData(32, 32, 5, 8, "f32")]
    [InlineData(32, 32, 5, 12, "f32")]
    [InlineData(32, 32, 5, 16, "f32")]
    [InlineData(32, 32, 5, 24, "f32")]
    [InlineData(32, 32, 5, 32, "f32")]
    [InlineData(32, 32, 5, 48, "f32")]
    [InlineData(32, 32, 5, 64, "f32")]
    [InlineData(32, 32, 5, 96, "f32")]
    [InlineData(32, 32, 5, 128, "f32")]
    [InlineData(32, 32, 5, 256, "f32")]
    [InlineData(32, 32, 7, 8, "f32")]
    [InlineData(32, 32, 7, 12, "f32")]
    [InlineData(32, 32, 7, 16, "f32")]
    [InlineData(32, 32, 7, 24, "f32")]
    [InlineData(32, 32, 7, 32, "f32")]
    [InlineData(32, 32, 7, 48, "f32")]
    [InlineData(32, 32, 7, 64, "f32")]
    [InlineData(32, 32, 7, 96, "f32")]
    [InlineData(32, 32, 7, 128, "f32")]
    [InlineData(32, 32, 7, 256, "f32")]
    public void Conv1dLayerStack(int channels, int outputs, int taps, int rows, string wtype)
    {
        RequireBenchVulkanOrCuda();
        // Enough layers that an execution keeps the GPU busy for milliseconds: with 64 layers of ~5-20 us an M6 runs every execution at a
        // lower clock (1.4-3x the per-layer time at 256 layers, the same for every form). 256 layers, fewer for big weights (512 MB in all).
        long weightBytes = (long)channels * outputs * taps * DataType.Get(wtype).ElementSize;
        int layers = (int)Math.Clamp((512L << 20) / weightBytes, 16, 256);
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels);
        var h = x;
        long padLeft = (taps - 1) / 2, padRight = taps - 1 - padLeft;
        for (int i = 0; i < layers; i++)
        {
            int cin = i % 2 == 0 ? channels : outputs, cout = i % 2 == 0 ? outputs : channels;
            var w = tg.RandW($"w{i}", DataType.Get(wtype), 1f / MathF.Sqrt(cin * taps), cout, cin, taps);
            var b = tg.RandW($"b{i}", DataType.F32, 0.1f, cout);
            h = tg.B.Emit1("Conv1d", [h, w, b], Attributes.From(("stride", 1L), ("pad_left", padLeft), ("pad_right", padRight), ("dilation", 1L)));
        }

        tg.B.Output("y", h);
        using var m = Compile(tg.B.Build(), rows);
        Feed(m, x, (long)rows * channels);
        var p = new RunParameters();
        p.Symbols["T"] = rows;
        p.Scalars["n_past"] = 0;
        var seg = (IProfiledSegment)m.Segments[0];
        var warm = System.Diagnostics.Stopwatch.StartNew();
        while (warm.ElapsedMilliseconds < 300)
        {
            m.Run(p);
        }

        double runMs = double.MaxValue;
        for (int i = 0; i < 50; i++)
        {
            m.Run(p);
            runMs = Math.Min(runMs, seg.LastGpuMs);
        }

        var (_, rep) = Profile(m, rows, 5);
        string form = Environment.GetEnvironmentVariable("SHARPLIGHT_CONV1D_GEMM_MIN_ROWS") switch { "0" => "direct", null => "default", var v => "gemm>=" + v };
        Console.WriteLine($"BENCH conv1dstack {TestSwitches.Provider} {form,-7} {channels}<->{outputs} k{taps} {rows,2} rows {wtype} product {(long)channels * outputs * taps}: "
            + $"{runMs * 1000 / layers,8:F2} us/layer ({layers} layers)\n{rep}");
        GpuNeighbours.WarnIfShared();
    }

    /// <summary>
    /// #1861: times a few Conv1d layer stacks side by side in one process for <c>SHARPLIGHT_BENCH_SECONDS</c> (default 20 s) and prints
    /// the fastest GPU time per layer of each stack in every 1 s window, plus the execution's wall time. Shows whether the M6's slow state
    /// (2-3x per small kernel) flips within a process and whether it hits every stack at once.
    /// </summary>
    [Fact]
    public void Conv1dStackStates()
    {
        RequireBenchVulkanOrCuda();
        double seconds = FeatureToggles.ReadDouble("SHARPLIGHT_BENCH_SECONDS") ?? 20;
        // SHARPLIGHT_BENCH_STACKS=channels:taps:rows,... (square f32 layers) replaces the default stacks.
        var stacks = FeatureToggles.Read("SHARPLIGHT_BENCH_STACKS") ?? "64:7:1,64:3:4,128:3:2,512:3:8";
        var cases = stacks.Split(',').Select(v => v.Split(':').Select(int.Parse).ToArray()).Select(v => (Name: $"{v[0]}k{v[1]}r{v[2]}", C: v[0], K: v[1], Rows: v[2])).ToArray();
        var models = new List<(string Name, CompiledModel M, RunParameters P, IProfiledSegment Seg, int Layers)>();
        foreach (var (name, c, k, rows) in cases)
        {
            const int layers = 256;
            var tg = new TG();
            var x = tg.InF("x", TG.T, c);
            var h = x;
            long padLeft = (k - 1) / 2, padRight = k - 1 - padLeft;
            for (int i = 0; i < layers; i++)
            {
                var w = tg.RandW($"w{i}", DataType.F32, 1f / MathF.Sqrt(c * k), c, c, k);
                var b = tg.RandW($"b{i}", DataType.F32, 0.1f, c);
                h = tg.B.Emit1("Conv1d", [h, w, b], Attributes.From(("stride", 1L), ("pad_left", padLeft), ("pad_right", padRight), ("dilation", 1L)));
            }

            tg.B.Output("y", h);
            var m = Compile(tg.B.Build(), rows);
            Feed(m, x, (long)rows * c);
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            p.Scalars["n_past"] = 0;
            models.Add((name, m, p, (IProfiledSegment)m.Segments[0], layers));
            if (FeatureToggles.ReadBool("SHARPLIGHT_BENCH_PROFILE") is true)
            {
                Console.WriteLine($"{name}:\n{Profile(m, rows, 3).Report}");
                ((IProfiledSegment)m.Segments[0]).Profile = false;
            }
        }

        try
        {
            var total = System.Diagnostics.Stopwatch.StartNew();
            var mins = new double[models.Count];
            var walls = new double[models.Count];
            double next = 1;
            Console.WriteLine("BENCH conv1dstates  t[s]  " + string.Join("  ", models.Select(m => $"{m.Name,10} (wall)")) + "  us/layer");
            while (total.Elapsed.TotalSeconds < seconds)
            {
                Array.Fill(mins, double.MaxValue);
                Array.Fill(walls, double.MaxValue);
                while (total.Elapsed.TotalSeconds < next)
                {
                    for (int i = 0; i < models.Count; i++)
                    {
                        var (_, m, p, seg, layers) = models[i];
                        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                        m.Run(p);
                        double gpu = seg.LastGpuMs;
                        double wall = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                        mins[i] = Math.Min(mins[i], gpu * 1000 / layers);
                        walls[i] = Math.Min(walls[i], wall * 1000 / layers);
                    }
                }

                Console.WriteLine($"BENCH conv1dstates {next,5:F0}  " + string.Join("  ", mins.Select((v, i) => $"{v,6:F2} ({walls[i],5:F2})")));
                next += 1;
            }

            GpuNeighbours.WarnIfShared();
        }
        finally
        {
            foreach (var m in models)
            {
                m.M.Dispose();
            }
        }
    }

    [Fact]
    public void ConvLayers()
    {
        RequireBench();
        ConvBench("3x3 256->256 14x14", 1, 256, 14, 14, 256, 3, 1, 1, 1);
        ConvBench("3x3 256->256 14x14 N=8", 8, 256, 14, 14, 256, 3, 1, 1, 1);
        ConvBench("1x1 1024->256 14x14", 1, 1024, 14, 14, 256, 1, 1, 0, 1);
        ConvBench("1x1 256->1024 14x14", 1, 256, 14, 14, 1024, 1, 1, 0, 1);
        ConvBench("1x1 64->256 56x56", 1, 64, 56, 56, 256, 1, 1, 0, 1);
        ConvBench("1x1 256->64 56x56", 1, 256, 56, 56, 64, 1, 1, 0, 1);
        ConvBench("3x3 64->64 56x56", 1, 64, 56, 56, 64, 3, 1, 1, 1);
        ConvBench("3x3 128->128 28x28", 1, 128, 28, 28, 128, 3, 1, 1, 1);
        ConvBench("3x3 512->512 7x7", 1, 512, 7, 7, 512, 3, 1, 1, 1);
        ConvBench("1x1 2048->512 7x7", 1, 2048, 7, 7, 512, 1, 1, 0, 1);
        ConvBench("7x7 s2 3->64 224x224 (stem)", 1, 3, 224, 224, 64, 7, 2, 3, 1);
        ConvBench("dw 3x3 32ch 112x112", 1, 32, 112, 112, 32, 3, 1, 1, 32);
        ConvBench("dw 3x3 s2 144ch 56x56", 1, 144, 56, 56, 144, 3, 2, 1, 144);
        ConvBench("dw 3x3 960ch 14x14", 1, 960, 14, 14, 960, 3, 1, 1, 960);
        ConvBench("grouped 3x3 g32 128->128 28x28", 1, 128, 28, 28, 128, 3, 1, 1, 32);
        ConvBench("3x3 64->64 112x112 N=4", 4, 64, 112, 112, 64, 3, 1, 1, 1);
    }

    // ---- ResNet-50 (inference, BN folded into conv bias) ------------------------------------------
    private sealed class Net(TG tg)
    {
        public TG G => tg;
        private int _i;
        public Value Conv(Value x, int c, int o, int k, int s, int p, bool relu)
        {
            var w = tg.RandW($"w{_i}", DataType.F32, MathF.Sqrt(2f / (c * k * k)) * 1.7f, o, c, k, k);
            var b = tg.RandW($"b{_i++}", DataType.F32, 0.05f, o);
            var y = tg.B.Emit1("Conv", [x, w, b], Attributes.From(("strides", new long[] { s, s }), ("pads", new long[] { p, p, p, p })));
            return relu ? tg.B.Unary("Relu", y) : y;
        }
    }

    internal static ComputeGraph BuildResNet50(out TG tgOut, out Value input)
    {
        var tg = new TG("resnet50");
        tgOut = tg;
        var n = new Net(tg);
        var x = tg.InF("image", TG.T, 3, 224, 224);
        input = x;
        var h = n.Conv(x, 3, 64, 7, 2, 3, true);
        h = tg.B.Emit1("Pool", [h], Attributes.From(("mode", "max"), ("kernel", new long[] { 3, 3 }), ("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 })));
        int c = 64;
        int[] blocks = [3, 4, 6, 3], widths = [64, 128, 256, 512];
        for (int stage = 0; stage < 4; stage++)
        {
            for (int b = 0; b < blocks[stage]; b++)
            {
                int s = b == 0 && stage > 0 ? 2 : 1;
                int w = widths[stage];
                int o = w * 4;
                var y = n.Conv(h, c, w, 1, 1, 0, true);
                y = n.Conv(y, w, w, 3, s, 1, true);
                y = n.Conv(y, w, o, 1, 1, 0, false);
                var sc = b == 0 ? n.Conv(h, c, o, 1, s, 0, false) : h;
                h = tg.B.Unary("Relu", tg.B.Add(y, sc));
                c = o;
            }
        }

        h = tg.B.Emit1("Reduce", [h], Attributes.From(("mode", "mean"), ("axes", new long[] { 2, 3 }), ("keepdims", false)));
        var fc = tg.RandW("fc.w", DataType.F32, 0.05f, 1000, 2048);
        tg.B.Output("logits", tg.B.MatMul(h, fc));
        return tg.B.Build();
    }

    [Fact]
    public void ResNet50()
    {
        RequireBench();
        var g = BuildResNet50(out _, out var input);
        foreach (int batch in new[] { 1, 8 })
        {
            using var m = Compile(g, maxTokens: 8);
            Feed(m, input, (long)batch * 3 * 224 * 224);
            var (ms, rep) = Profile(m, batch, iters: 10);
            Console.WriteLine($"BENCH resnet50 batch {batch}: GPU {ms:F2} ms\n{rep}");
        }
    }

    /// <summary>
    /// The chunked gated delta rule's three launches at Qwen3.8-27B's shapes (16 key heads, 48 value heads, 128 / 128, f32 state;
    /// #164): per-launch minima of <c>delta_chunk_qk</c> / <c>prep</c> / <c>state</c> at T = 512 / 2048 / 8192. Both providers
    /// (<c>SHARPLIGHT_TEST_PROVIDER=cuda</c>); <c>reduced</c> takes the one-part f16 form, otherwise the two-part split.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ChunkedDeltaRule(bool reduced)
    {
        RequireBenchVulkanOrCuda();
        const int hk = 16;
        const int hv = 48;
        const int dk = 128;
        const int dv = 128;
        const int maxRows = 8192;
        var tg = new TG();
        var q = tg.InF("q", TG.T, hk, dk);
        var k = tg.InF("k", TG.T, hk, dk);
        var v = tg.InF("v", TG.T, hv, dv);
        var g = tg.InF("g", TG.T, hv);
        var b = tg.InF("b", TG.T, hv);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, hv, dv, dk);
        tg.B.Output("o", tg.B.Emit("GatedDeltaRule", [tg.B.L2Norm(q, 1e-6f), tg.B.L2Norm(k, 1e-6f), v, g, b, st],
            Attributes.From(("scale", 1f / MathF.Sqrt(dk))), writes: [st])[0]);
        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = maxRows, MatrixPrecision = reduced ? MatrixPrecision.Reduced : MatrixPrecision.Strict },
            DeviceReserveBytes = 0,
        });
        Feed(m, q, (long)maxRows * hk * dk);
        Feed(m, k, (long)maxRows * hk * dk);
        Feed(m, v, (long)maxRows * hv * dv);
        m.SetInput(g, MemoryMarshal.AsBytes(Rnd.F((long)maxRows * hv, 2).Select(x => -Math.Abs(x) * 0.1f).ToArray().AsSpan()));
        m.SetInput(b, MemoryMarshal.AsBytes(Rnd.F((long)maxRows * hv, 3).Select(Math.Abs).ToArray().AsSpan()));
        foreach (int rows in new[] { 512, 2048, 8192 })
        {
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var (data, report) = ProfileRuns(m.Segments[0], () => m.Run(p), 20);
            string Us(string kernel) => string.Join(" / ", data.Where(e => e.Key.Contains(kernel, StringComparison.Ordinal)).Select(e => $"{e.Value.MinMs * 1e3:F1}"));
            Console.WriteLine($"BENCH delta_chunk {TestSwitches.Provider} parts={(reduced ? 1 : 2)} T={rows}: state {Us("delta_chunk_state")}{Us("delta_chunk_rows")} us, "
                + $"prep {Us("delta_chunk_prep")} us, qk {Us("delta_chunk_qk")} us\n{report}");
        }
    }

    /// <summary>
    /// The per-head gated RmsNorm of a gated DeltaNet layer before its fp8 output projection at Qwen3.8-27B's shapes (48 value heads of
    /// 128, out projection 6144 → 5120 E4M3; #1215): per-launch minima of the norm (it writes the projection's E4M3 rows from the prefill
    /// copy rows on) and the GEMM at T = 16 / 512 / 2048. Both providers (<c>SHARPLIGHT_TEST_PROVIDER=cuda</c>).
    /// </summary>
    [Fact]
    public void GatedNormIntoFp8Projection()
    {
        RequireBenchVulkanOrCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        const int heads = 48;
        const int headDim = 128;
        const int n = 5120;
        const int maxRows = 2048;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, heads * headDim);
        var z = tg.InF("z", TG.T, heads * headDim);
        var normed = b.RmsNorm(b.Reshape(x, 0, heads, headDim), tg.RandW("nw", DataType.F32, 1f, headDim), 1e-6f);
        var gated = b.Mul(normed, b.Silu(b.Reshape(z, 0, heads, headDim)));
        var w = tg.W("wo", DataType.F8E4M3_B128, new Shape(n, heads * headDim), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)n * heads * headDim, 61, 0.05f));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)heads * headDim), w));
        using var m = Compile(b.Build(), maxRows);
        Feed(m, x, (long)maxRows * heads * headDim);
        Feed(m, z, (long)maxRows * heads * headDim);
        foreach (int rows in new[] { 16, 512, 2048 })
        {
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var (data, report) = ProfileRuns(m.Segments[0], () => m.Run(p), 20);
            string Us(string kernel) => string.Join(" / ", data.Where(e => e.Key.Contains(kernel, StringComparison.Ordinal)).Select(e => $"{e.Value.MinMs * 1e3:F1}"));
            Console.WriteLine($"BENCH gated_norm {TestSwitches.Provider} T={rows}: norm {Us("RmsNorm")} us\n{report}");
        }
    }

    /// <summary>
    /// The gated delta rule feeding the per-head gated RmsNorm and the fp8 output projection at Qwen3.8-27B's shapes (16 key / 48 value heads
    /// of 128, out projection 6144 → 5120 E4M3; #1229): per-launch minima of the rule's state pass and the norm at T = 256 to 4096 (#1253). From the
    /// prefill copy rows on the rule stores its output as bf16 and the norm loads it so; <c>SHARPLIGHT_DELTA_OUT_BF16=0</c> for "before".
    /// </summary>
    [Fact]
    public void DeltaRuleIntoGatedNorm()
    {
        RequireBenchVulkanOrCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        const int hk = 16;
        const int hv = 48;
        const int d = 128;
        const int n = 5120;
        const int maxRows = 4096;
        var tg = new TG();
        var b = tg.B;
        var q = tg.InF("q", TG.T, hk, d);
        var k = tg.InF("k", TG.T, hk, d);
        var v = tg.InF("v", TG.T, hv, d);
        var g = tg.InF("g", TG.T, hv);
        var beta = tg.InF("beta", TG.T, hv);
        var z = tg.InF("z", TG.T, hv * d);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, hv, d, d);
        var o = b.Emit("GatedDeltaRule", [b.L2Norm(q, 1e-6f), b.L2Norm(k, 1e-6f), v, g, beta, st], Attributes.From(("scale", 1f / MathF.Sqrt(d))), writes: [st])[0];
        var gated = b.Mul(b.RmsNorm(o, tg.RandW("nw", DataType.F32, 1f, d), 1e-6f), b.Silu(b.Reshape(z, 0, hv, d)));
        var w = tg.W("wo", DataType.F8E4M3_B128, new Shape(n, hv * d), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)n * hv * d, 61, 0.05f));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)hv * d), w));
        using var m = Compile(b.Build(), maxRows);
        Feed(m, q, (long)maxRows * hk * d);
        Feed(m, k, (long)maxRows * hk * d);
        Feed(m, v, (long)maxRows * hv * d);
        Feed(m, g, (long)maxRows * hv);
        Feed(m, beta, (long)maxRows * hv);
        Feed(m, z, (long)maxRows * hv * d);
        foreach (int rows in new[] { 256, 512, 1024, 2048, 4096 })
        {
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var (data, report) = ProfileRuns(m.Segments[0], () => m.Run(p), 20);
            string Us(string kernel) => string.Join(" / ", data.Where(e => e.Key.Contains(kernel, StringComparison.Ordinal)).Select(e => $"{e.Value.MinMs * 1e3:F1}"));
            Console.WriteLine($"BENCH delta_gated_norm {TestSwitches.Provider} T={rows}: state {Us("delta_chunk_state")}{Us("delta_chunk_rows")} us, norm {Us("RmsNorm")} us\n{report}");
        }
    }

    /// <summary>
    /// The gated DeltaNet mixer's conv and delta rule at Qwen3.8-27B's shapes (16 key / 48 value heads of 128: a 10,240-channel conv, v 6,144
    /// channels of it) under <see cref="MatrixPrecision.Reduced"/> (#1248): per-launch minima of <c>conv1d_tokens</c> and the rule's state
    /// pass at T = 512 / 2048. From the prefill copy rows on the conv stores v as bf16 and the rule loads it so;
    /// <c>SHARPLIGHT_CONV_V_BF16=0</c> for "before". With <paramref name="projected"/> (#1305) the conv input is the product of the 27B
    /// layer's fp8 in-projection [5120 → 10240], which (on the CUDA FP8 GEMM of Ada) stores it as bf16 from 65 rows on; the GEMM's µs are
    /// printed too. <c>SHARPLIGHT_CONV_IN_BF16=0</c> for "before".
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ConvIntoDeltaRule(bool projected)
    {
        RequireBenchVulkanOrCuda();
        const int hidden = 5120;
        const int hk = 16;
        const int hv = 48;
        const int d = 128;
        const int taps = 4;
        const int maxRows = 2048;
        int keyWidth = hk * d, channels = (2 * keyWidth) + (hv * d);
        var tg = new TG();
        var b = tg.B;
        var input = tg.InF(projected ? "h" : "x", TG.T, projected ? hidden : channels);
        var x = projected
            ? b.MatMul(input, tg.W("wqkv", DataType.F8E4M3_B128, new Shape(channels, hidden), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)channels * hidden, 71, 0.05f)))
            : input;
        var g = tg.InF("g", TG.T, hv);
        var beta = tg.InF("beta", TG.T, hv);
        var cs = tg.State("cs", DataType.F32, StateKind.Recurrent, taps - 1, channels);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, hv, d, d);
        var mixed = b.Emit("CausalConv1d", [x, tg.RandW("cw", DataType.F32, 1f, channels, taps), cs], Attributes.From(("activation", "silu")), writes: [cs])[0];
        var q = b.L2Norm(b.Reshape(b.Slice(mixed, 1, 0, keyWidth), 0, hk, d), 1e-6f);
        var k = b.L2Norm(b.Reshape(b.Slice(mixed, 1, keyWidth, keyWidth), 0, hk, d), 1e-6f);
        var v = b.Reshape(b.Slice(mixed, 1, 2L * keyWidth, (long)hv * d), 0, hv, d);
        b.Output("o", b.Emit("GatedDeltaRule", [q, k, v, g, beta, st], Attributes.From(("scale", 1f / MathF.Sqrt(d))), writes: [st])[0]);
        using var m = CompiledModel.Compile(b.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = maxRows, MatrixPrecision = MatrixPrecision.Reduced },
            DeviceReserveBytes = 0,
        });
        Feed(m, input, (long)maxRows * (projected ? hidden : channels));
        Feed(m, g, (long)maxRows * hv);
        Feed(m, beta, (long)maxRows * hv);
        foreach (int rows in new[] { 512, 2048 })
        {
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var (data, report) = ProfileRuns(m.Segments[0], () => m.Run(p), 20);
            string Us(string kernel) => string.Join(" / ", data.Where(e => e.Key.Contains(kernel, StringComparison.Ordinal)).Select(e => $"{e.Value.MinMs * 1e3:F1}"));
            Console.WriteLine($"BENCH conv_delta {TestSwitches.Provider} T={rows}{(projected ? " projected" : "")}: conv1d_tokens {Us("conv1d_tokens")} us, "
                + $"state {Us("delta_chunk_state")}{Us("delta_chunk_rows")} us{(projected ? $", in-projection {Us("gemm_fp8_native")} us" : "")}\n{report}");
        }
    }

    /// <summary>
    /// <see cref="ChunkedDeltaRule"/> on multi-sequence batches (#1108): prompts of 256 / 512 / 2048 rows, 8 / 4 / 1 of them per step
    /// (2,048 rows; the serving benchmark's prompt step is 8 x 256), each from a fresh state. 4 key / 16 value heads size the grids of a smaller
    /// model, where the state pass's form changes with the batch (#1116, <c>DeltaChunkRowsForm</c>).
    /// </summary>
    [Theory]
    [InlineData(false, 16, 48)]
    [InlineData(true, 16, 48)]
    [InlineData(false, 4, 16)]
    [InlineData(true, 4, 16)]
    public void ChunkedDeltaRuleMultiSequence(bool reduced, int hk, int hv)
    {
        RequireBenchVulkanOrCuda();
        const int dk = 128;
        const int dv = 128;
        const int rows = 2048;
        const int slots = 8;
        var tg = new TG();
        var q = tg.InF("q", TG.T, hk, dk);
        var k = tg.InF("k", TG.T, hk, dk);
        var v = tg.InF("v", TG.T, hv, dv);
        var g = tg.InF("g", TG.T, hv);
        var b = tg.InF("b", TG.T, hv);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, hv, dv, dk);
        tg.B.Output("o", tg.B.Emit("GatedDeltaRule", [tg.B.L2Norm(q, 1e-6f), tg.B.L2Norm(k, 1e-6f), v, g, b, st],
            Attributes.From(("scale", 1f / MathF.Sqrt(dk))), writes: [st])[0]);
        var graph = MultiSequence.Transform(tg.B.Build(), slots).Graph;
        Value In(string name) => graph.Inputs.Single(x => x.Name == name);
        using var m = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions
            {
                MaxTokens = rows, MatrixPrecision = reduced ? MatrixPrecision.Reduced : MatrixPrecision.Strict, SymbolBounds = new Dictionary<string, long> { [WellKnown.RunSymbol] = slots },
            },
            DeviceReserveBytes = 0,
        });
        Feed(m, In("q"), (long)rows * hk * dk);
        Feed(m, In("k"), (long)rows * hk * dk);
        Feed(m, In("v"), (long)rows * hv * dv);
        m.SetInput(In("g"), MemoryMarshal.AsBytes(Rnd.F((long)rows * hv, 2).Select(x => -Math.Abs(x) * 0.1f).ToArray().AsSpan()));
        m.SetInput(In("b"), MemoryMarshal.AsBytes(Rnd.F((long)rows * hv, 3).Select(Math.Abs).ToArray().AsSpan()));
        foreach (int runRows in new[] { 256, 512, 2048 })
        {
            int runs = rows / runRows;
            var seqRows = new int[rows * 4];
            var table = new int[runs * 4];
            for (int u = 0; u < runs; u++)
            {
                for (int i = 0; i < runRows; i++)
                {
                    int r = u * runRows + i;
                    seqRows[r * 4] = u;
                    seqRows[r * 4 + 1] = i;
                    seqRows[r * 4 + 2] = runRows;
                    seqRows[r * 4 + 3] = u;
                }

                table[u * 4] = u;
                table[u * 4 + 1] = u * runRows;
                table[u * 4 + 2] = runRows;
                table[u * 4 + 3] = 0;
            }

            m.SetInput(In(MultiSequence.RowsInput), MemoryMarshal.AsBytes(seqRows.AsSpan()));
            m.SetInput(In("sequence_runs"), MemoryMarshal.AsBytes(table.AsSpan()));
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            p.Symbols[WellKnown.RunSymbol] = runs;
            m.Run(p);
            var (data, report) = ProfileRuns(m.Segments[0], () => m.Run(p), 20);
            string Us(string kernel) => string.Join(" / ", data.Where(e => e.Key.Contains(kernel, StringComparison.Ordinal)).Select(e => $"{e.Value.MinMs * 1e3:F1}"));
            Console.WriteLine($"BENCH delta_chunk {TestSwitches.Provider} parts={(reduced ? 1 : 2)} heads={hv} {runs} x {runRows}: state {Us("delta_chunk_state")}{Us("delta_chunk_rows")} us, "
                + $"prep {Us("delta_chunk_prep")} us, qk {Us("delta_chunk_qk")} us\n{report}");
        }
    }

    /// <summary>
    /// NeighborhoodAttention2D (#1280, #1152) at OneFormer DiNAT-L's shapes for a 640 px input (head dim 32, kernel 11): stage 0 (160², 6 heads, dilation 1,
    /// and dilation 20 on the grid padded to 220²), stage 1 (80², 12 heads; dilation 10 padded to 110²), stage 2 (40², 24 heads, dilation 3), stage 3 (20², 48 heads).
    /// GPU time per launch (minimum over runs) and the bytes of q, k, v and the output it must move at least.
    /// </summary>
    [Theory]
    [InlineData(160, 160, 6, 1)]
    [InlineData(220, 220, 6, 20)]
    [InlineData(80, 80, 12, 1)]
    [InlineData(110, 110, 12, 10)]
    [InlineData(40, 40, 24, 1)]
    [InlineData(40, 40, 24, 3)]
    [InlineData(20, 20, 48, 1)]
    public void NeighborhoodAttention(int height, int width, int heads, int dilation)
    {
        Gpu.Require();
        Assert.SkipUnless(TestSwitches.BenchmarksEnabled, "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int Kernel = 11;
        const int Dim = 32;
        int n = height * width;
        int c = heads * Dim;
        int side = (2 * Kernel) - 1;
        var tg = new TG();
        var q = tg.InF("q", n, c);
        var k = tg.InF("k", n, c);
        var v = tg.InF("v", n, c);
        var rpb = tg.RandW("rpb", DataType.F32, 0.1f, heads, side, side);
        tg.B.Output("y", tg.B.Emit1("NeighborhoodAttention2D", [q, k, v, rpb], Attributes.From(("height", (long)height), ("width", (long)width),
            ("kernel", (long)Kernel), ("dilation", (long)dilation), ("heads", (long)heads))));
        using var m = Compile(tg.B.Build());
        Feed(m, q, (long)n * c);
        Feed(m, k, (long)n * c);
        Feed(m, v, (long)n * c);
        var seg = (IProfiledSegment)m.Segments[0];
        var p = new RunParameters();
        m.Run(p);
        var best = MinPerRun(seg, () => m.Run(p), 30);
        double ms = best.Where(e => e.Key.StartsWith("natten", StringComparison.Ordinal)).Sum(e => e.Value);
        double gb = 4.0 * n * c * sizeof(float) * 1e-9;
        double gflop = 4.0 * n * c * Kernel * Kernel * 1e-9;
        Console.WriteLine($"BENCH natten {TestSwitches.Provider} {height}x{width} heads {heads}x{Dim} k{Kernel} d{dilation}: {ms * 1000,8:F1} us, "
            + $"{gb / (ms * 1e-3),6:F0} GB/s q/k/v/out, {gflop / ms,6:F2} TFLOP/s\n{seg.ProfileReport(4)}");
    }

    /// <summary>
    /// The packed Lstm recurrence (<c>lstm.slang</c>, one workgroup per sequence; #1894): minimum time per launch over
    /// <paramref name="sequences"/> sequences of <paramref name="steps"/> steps at hidden size <paramref name="hidden"/>, f16 or f32 recurrent
    /// weights. <c>SHARPLIGHT_LSTM_KS</c> overrides the lowering's K split (the bench prints the chosen one).
    /// </summary>
    [Theory]
    [InlineData(256, 1, 17, "f16")]
    [InlineData(256, 28, 17, "f16")]
    [InlineData(256, 64, 17, "f16")]
    [InlineData(256, 64, 17, "f32")]
    [InlineData(256, 128, 17, "f16")]
    [InlineData(256, 170, 17, "f16")]
    [InlineData(256, 220, 17, "f16")]
    [InlineData(256, 340, 17, "f16")]
    [InlineData(256, 512, 17, "f16")]
    [InlineData(512, 8, 40, "f16")]
    [InlineData(512, 8, 40, "f32")]
    [InlineData(512, 128, 40, "f16")]
    [InlineData(512, 128, 40, "f32")]
    [InlineData(512, 170, 40, "f16")]
    [InlineData(512, 220, 40, "f16")]
    [InlineData(512, 256, 40, "f16")]
    public void Lstm(int hidden, int sequences, int steps, string weights)
    {
        RequireBenchVulkanOrCuda();
        var tg = new TG();
        var gates = tg.InF("g", TG.T, 4 * hidden);
        var spans = tg.B.Input("spans", InputRole.Other, DataType.I32, new Shape(Dim.Sym(WellKnown.RunSymbol), 2));
        var w = tg.RandW("w", weights == "f16" ? DataType.F16 : DataType.F32, 0.1f, 4 * hidden, hidden);
        tg.B.Output("y", tg.B.Emit1("Lstm", [gates, w, spans], null));
        long rows = (long)sequences * steps;
        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = rows, SymbolBounds = new Dictionary<string, long> { [WellKnown.RunSymbol] = sequences } },
            DeviceReserveBytes = 0,
        });
        Feed(m, gates, rows * 4 * hidden);
        int[] spanData = [.. Enumerable.Range(0, sequences).SelectMany(s => new[] { s * steps, steps })];
        m.SetInput(spans, MemoryMarshal.AsBytes(spanData.AsSpan()));
        var p = new RunParameters();
        p.Symbols["T"] = rows;
        p.Symbols[WellKnown.RunSymbol] = sequences;
        p.Scalars["n_past"] = 0;
        m.Run(p);
        var (data, report) = ProfileRuns(m.Segments[0], () => m.Run(p), 30);
        double us = data.Where(e => e.Key.StartsWith("lstm", StringComparison.Ordinal)).Sum(e => e.Value.MinMs) * 1e3;
        Console.WriteLine($"BENCH lstm {TestSwitches.Provider} H={hidden} {sequences}x{steps} {weights} KS={Environment.GetEnvironmentVariable("SHARPLIGHT_LSTM_KS") ?? "default"}: {us,8:F1} us\n{report}");
    }
}
