using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Tests;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Next-layer expert prediction (<see cref="ExpertPrediction"/>) for routed experts on disk: the compiled graph applies the next layer's router
/// to the current layer's hidden state in a CPU segment of its own, the store reads the predicted experts ahead, and the outputs stay those
/// of the resident experts bit for bit.
/// </summary>
public sealed class DiskExpertPredictionTests
{
    private const int Hidden = 64;
    private const int Inner = 32;
    private const int Experts = 64;
    private const int Slots = 4;
    private const int Layers = 3;

    // Per layer: a dense product, then a routed MoE block (RmsNorm, router, top-k, softmax over the selected scores, gate / up / down).
    // With streams > 0 the residual is streams copies wide and the block input is mixed from them (hyper-connections) instead of normalized.
    private static ComputeGraph BuildGraph(FileWeights file, out Value x, out long denseBytes, int streams = 0)
    {
        const int Rank = 8;
        int width = Hidden * Math.Max(1, streams);
        var tg = new TestGraph();
        Value Weight(string name, int seed, params long[] dims)
        {
            var info = file.AddF32(name, Kit.Rand((int)dims.Aggregate(1L, (a, b) => a * b), seed, 0.2f), dims);
            tg.Weights[name] = info;
            return tg.B.Weight(name);
        }

        x = tg.InF("x", TestGraph.T, width);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            // A small residual update: consecutive layers see similar hidden states, as in a real model.
            h = tg.B.Add(h, tg.B.MatMul(h, tg.WF($"dense{layer}", Kit.Rand(width * width, layer, 0.02f), width, width)));
            Value normed;
            if (streams > 0)
            {
                string p = $"mix{layer}.";
                tg.WF(p + "norm.weight", Enumerable.Repeat(1f, width).ToArray(), width);
                tg.WF(p + "down.weight", Kit.Rand(Rank * width, 50, 0.2f), Rank, width);
                tg.WF(p + "up.weight", Kit.Rand(width * Rank, 60, 0.2f), width, Rank);
                normed = HyperConnections.Mix(tg.B, h, p, streams, Hidden, 1e-6f).Mixed;
            }
            else
            {
                normed = tg.B.RmsNorm(h, tg.WF($"norm{layer}", Enumerable.Repeat(1f, Hidden).ToArray(), Hidden), 1e-6f);
            }

            // Every layer routes with the same router, so the prediction from the previous layer is mostly right.
            var logits = tg.B.MatMul(normed, tg.WF($"router{layer}", Kit.Rand(Hidden * Experts, 99, 1f), Hidden, Experts));
            var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
            var ids = top[1];
            var slotWeights = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
            var gate = tg.B.Emit1("MatMulId", [normed, Weight($"gate{layer}", 10 + layer, Experts, Inner, Hidden), ids]);
            var up = tg.B.Emit1("MatMulId", [normed, Weight($"up{layer}", 20 + layer, Experts, Inner, Hidden), ids]);
            var act = tg.B.Mul(tg.B.Emit1("Silu", [gate]), up);
            var down = tg.B.Emit1("MatMulId", [act, Weight($"down{layer}", 30 + layer, Experts, Hidden, Inner), ids]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeights), 0, 2, 1)]);
            var block = tg.B.Reshape(summed, 0, Hidden);
            h = tg.B.Add(h, streams > 0 ? HyperConnections.Expand(tg.B, block, streams) : block);
        }

        tg.B.Output("y", h);
        denseBytes = Layers * (2 * (long)width * width + Hidden * Experts + width + (streams > 0 ? 2 * Rank * width : 0)) * sizeof(float);
        return tg.B.Build();
    }

    private static PlacementOptions Options(IComputeDevice device, IComputeDevice fallback, long denseBytes, ExpertStore? store) => new()
    {
        Devices = [new DeviceSlot { Device = device, MemoryLimit = denseBytes + (64 << 10) }],
        Fallback = new DeviceSlot { Device = fallback },
        Compile = new CompileOptions
        {
            MaxTokens = 64,
            ContextLength = 4,
            DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot },
            DiskExperts = store,
        },
        DeviceReserveBytes = 0,
        SegmentReserveBytes = 0,
    };

    [Fact]
    public void PredictionsReadAheadWithoutChangingTheOutput()
    {
        using var file = new FileWeights();
        var graph = BuildGraph(file, out var x, out long denseBytes);
        using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        // The smallest cache (64 slots per pool) against 3 x 64 experts per weight: every token reads.
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(4)) { Gate = PredictionGate.Always };
        using var resident = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, null));
        using var disk = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, store));

        Assert.Equal(Layers, disk.Plan.DiskExpertGroups.Count);
        var predictions = disk.Plan.Segments.Where(s => s.Nodes.Any(n => n.Op == StandardOps.ExpertPrefetch)).ToList();
        Assert.Equal(Layers - 1, predictions.Count);
        Assert.All(predictions, s => Assert.Equal(1, s.DeviceSlot));
        // The prediction carries the router's top-k values next to the ids (the scores of the trace and of SHARPLIGHT_EXPERT_PREDICT_MASS).
        Assert.All(disk.Graph.Nodes.Where(n => n.Op == StandardOps.ExpertPrefetch), n => Assert.Equal(2, n.Inputs.Length));
        Assert.DoesNotContain(resident.Graph.Nodes, n => n.Op == StandardOps.ExpertPrefetch);

        float[] Run(CompiledModel m, int step)
        {
            Kit.Set(m, x, Kit.Rand(Hidden, 100 + step));
            var p = Kit.P(1);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        for (int step = 0; step < 6; step++)
        {
            Assert.Equal(Run(resident, step), Run(disk, step));
        }

        var stats = store.Statistics;
        Assert.Equal(6 * (Layers - 1), stats.Predictions);
        Assert.True(stats.PredictedReads > 0, stats.ToString());
        Assert.True(stats.PredictedUsed > 0, stats.ToString());
        Assert.True(stats.PredictedUsed <= stats.ReadAhead && stats.PredictedReads <= stats.Prefetched, stats.ToString());
    }

    [Fact]
    public void ARouterBehindAStreamMixerIsPredictedOnTheLayersDevice()
    {
        // Hyper-connections: the copied router starts at the next layer's mixer norm, and only the prefetch runs on the CPU fallback.
        using var file = new FileWeights();
        var graph = BuildGraph(file, out var x, out long denseBytes, streams: 4);
        using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(4)) { Gate = PredictionGate.Always };
        using var resident = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, null));
        using var disk = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, store));

        Assert.Equal(Layers, disk.Plan.DiskExpertGroups.Count);
        var predictions = disk.Plan.Segments.Where(s => s.Nodes.Any(n => n.Op == StandardOps.ExpertPrefetch)).ToList();
        Assert.Equal(Layers - 1, predictions.Count);
        Assert.All(predictions, s =>
        {
            Assert.Equal(1, s.DeviceSlot);
            Assert.All(s.Nodes, n => Assert.Equal(StandardOps.ExpertPrefetch, n.Op));
        });
        for (int step = 0; step < 6; step++)
        {
            float[] input = Kit.Rand(4 * Hidden, 100 + step);
            var p = Kit.P(1);
            var outputs = new[] { resident, disk }.Select(m =>
            {
                Kit.Set(m, x, input);
                m.Run(p);
                return Kit.Out(m, "y", p);
            }).ToArray();
            Assert.Equal(outputs[0], outputs[1]);
        }

        var stats = store.Statistics;
        Assert.Equal(6 * (Layers - 1), stats.Predictions);
        Assert.True(stats.PredictedUsed > 0, stats.ToString());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(4)]
    public void DecodePassesSkipPredictionsWhileTheCacheHoldsTheirExperts(int streams)
    {
        // The same token again and again: after the first pass every expert is cached, the passes read nothing, and the gate skips the
        // prediction segments (with streams, the copied mixer and router on the layer's device too). New tokens read again, and the passes
        // after them predict again. Prompt-sized passes always predict. Outputs equal the resident experts' throughout.
        using var file = new FileWeights();
        var graph = BuildGraph(file, out var x, out long denseBytes, streams);
        using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(4)) { Gate = new PredictionGate(true, MaxRows: 4, Reads: 0.5, Decay: 0) };
        using var resident = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, null));
        using var disk = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, store));
        int width = Hidden * Math.Max(1, streams);

        long Predictions() => store.Statistics.Predictions;
        void Step(int rows, int seed)
        {
            float[] input = Kit.Rand(rows * width, seed);
            var outputs = new[] { resident, disk }.Select(m =>
            {
                Kit.Set(m, x, input);
                var p = Kit.P(rows);
                m.Run(p);
                return Kit.Out(m, "y", p);
            }).ToArray();
            Assert.Equal(outputs[0], outputs[1]);
        }

        // First decode pass: predicts (nothing known yet). Second: the first read its experts, so it predicts. Then the cache holds them.
        Step(1, 100);
        Step(1, 100);
        Assert.Equal(2 * (Layers - 1), Predictions());
        for (int i = 0; i < 4; i++)
        {
            Step(1, 100);
        }

        var stats = store.Statistics;
        Assert.Equal(2 * (Layers - 1), stats.Predictions);
        Assert.Equal(6, stats.GatedPasses);
        Assert.Equal(4, stats.SkippedPredictionPasses);

        // Another token reads experts (that pass skipped, so its reads are misses); the pass after it predicts again.
        Step(1, 200);
        Assert.Equal(2 * (Layers - 1), Predictions());
        Step(1, 300);
        Assert.Equal(3 * (Layers - 1), Predictions());

        // A prompt-sized pass predicts whatever decode did before it.
        long before = Predictions();
        Step(8, 300);
        Assert.Equal(before + Layers - 1, Predictions());
        Assert.Equal(8, store.Statistics.GatedPasses);
    }

    [Fact]
    public void TrialsAlternateAndTheFasterModeRuns()
    {
        // Decode passes that read: a trial of 2 + 2 passes in ABBA order, then the mode with the shorter median time to the next pass runs 3
        // passes that read, then the next trial. Quiet passes skip without ending a run; a prompt-sized pass predicts and restarts.
        var gate = new PredictionGate(true, MaxRows: 4, Reads: 1, Decay: 0, TrialPasses: 2, RunPasses: 3);
        var state = new PredictionGateState();
        long now = 1;
        long tick = System.Diagnostics.Stopwatch.Frequency / 1000;
        var log = new List<string>();
        void Pass(long rows, long reads, double msOn, double msOff)
        {
            bool predict = state.Decide(gate, rows, reads, now, out char reason);
            log.Add($"{(predict ? 1 : 0)}{reason}");
            now += (long)((predict ? msOn : msOff) * tick);
        }

        Pass(1, 100, 30, 28);
        for (int i = 0; i < 8; i++)
        {
            Pass(1, 10, 30, 28);
        }

        Assert.Equal(["1f", "1t", "0t", "0t", "1t", "0r", "0r", "0r", "1t"], log);
        Assert.Equal((30.0, 28.0), state.LastTrial);

        // Predicting gets faster: it wins the next trial (its first pass still took 30 ms: median 27.5 against 28).
        log.Clear();
        for (int i = 0; i < 5; i++)
        {
            Pass(1, 10, 25, 28);
        }

        Assert.Equal(["0t", "0t", "1t", "1r", "1r"], log);
        Assert.Equal((27.5, 28.0), state.LastTrial);

        // Nothing read: skip, and the run goes on with the next pass that reads; then the next trial.
        log.Clear();
        Pass(1, 0, 25, 28);
        Pass(1, 0, 25, 28);
        Pass(1, 10, 25, 28);
        Pass(1, 10, 25, 28);
        Assert.Equal(["0q", "0q", "1r", "1t"], log);

        // A prompt predicts; the next decode pass is a first pass again.
        log.Clear();
        Pass(8, 0, 25, 28);
        Pass(1, 0, 25, 28);
        Pass(1, 0, 25, 28);
        Assert.Equal(["1p", "1f", "0q"], log);
    }

    [Fact]
    public void NoPredictionLayersAddNoPredictionNodes()
    {
        // TaskLoadOptions.ExpertPredictionLayers = 0: the experts stay on disk, nothing is predicted.
        using var file = new FileWeights();
        var graph = BuildGraph(file, out _, out long denseBytes);
        using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(4)) { PredictionLayers = 0 };
        using var disk = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, store));

        Assert.Equal(Layers, disk.Plan.DiskExpertGroups.Count);
        Assert.DoesNotContain(disk.Graph.Nodes, n => n.Op == StandardOps.ExpertPrefetch);
    }

    [Fact]
    public void PredictionsTwoLayersAheadReadAheadWithoutChangingTheOutput()
    {
        // TaskLoadOptions.ExpertPredictionLayers = 2 (SHARPLIGHT_EXPERT_PREDICT_AHEAD=2 as a toggle).
        using var file = new FileWeights();
        var graph = BuildGraph(file, out var x, out long denseBytes);
        using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(4)) { PredictionLayers = 2, Gate = PredictionGate.Always };
        using var resident = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, null));
        var disk = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, store));
        using (disk)
        {
            // Layer 0 predicts layers 1 and 2 (nearest first), layer 1 predicts layer 2.
            var prefetches = disk.Graph.Nodes.Where(n => n.Op == StandardOps.ExpertPrefetch).ToList();
            Assert.Equal(
                ["layers.1#experts:1", "layers.2#experts:2", "layers.2#experts:1"],
                prefetches.Select(n => $"{n.Attributes.Get("group", "")}:{n.Attributes.Get("ahead", 1L)}"));
            Assert.Equal(["layers.0", "layers.0", "layers.1"], prefetches.Select(n => n.Group));
            Assert.All(disk.Plan.Segments.Where(s => s.Nodes.Any(n => n.Op == StandardOps.ExpertPrefetch)), s => Assert.Equal(1, s.DeviceSlot));

            for (int step = 0; step < 6; step++)
            {
                Kit.Set(resident, x, Kit.Rand(Hidden, 100 + step));
                Kit.Set(disk, x, Kit.Rand(Hidden, 100 + step));
                var pr = Kit.P(1);
                var pd = Kit.P(1);
                resident.Run(pr);
                disk.Run(pd);
                Assert.Equal(Kit.Out(resident, "y", pr), Kit.Out(disk, "y", pd));
            }

            var stats = store.Statistics;
            Assert.Equal(6 * 3, stats.Predictions);
            Assert.True(stats.PredictedUsed > 0, stats.ToString());
        }
    }

    [Fact]
    public void ADriveWithALatencyPerReadReadsEveryRankAheadWithoutChangingTheOutput()
    {
        // The store's own reader (the emulated latency is read when it is created), widened to 32 with every rank read ahead (section 156).
        // The tuning's outcome is preset: the probe's timing depends on the host's load (on a busy 112-core host 8 reads of 20 ms overlapped
        // only half-way, #266); the probe's own decisions are ExpertReadTuningTests' (Core.Tests).
        var log = new List<string>();
        Environment.SetEnvironmentVariable(ExpertReaders.ReadLatencyVariable, "20000");
        ExpertStore store;
        try
        {
            store = new ExpertStore(cacheBytes: 1, log: log.Add) { PresetTuning = (32, true), Gate = PredictionGate.Always };
        }
        finally
        {
            Environment.SetEnvironmentVariable(ExpertReaders.ReadLatencyVariable, null);
        }

        using (store)
        {
            using var file = new FileWeights();
            var graph = BuildGraph(file, out var x, out long denseBytes);
            using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
            using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
            using var resident = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, null));
            using var disk = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, store));
            for (int step = 0; step < 4; step++)
            {
                Kit.Set(resident, x, Kit.Rand(Hidden, 100 + step));
                Kit.Set(disk, x, Kit.Rand(Hidden, 100 + step));
                var pr = Kit.P(1);
                var pd = Kit.P(1);
                resident.Run(pr);
                disk.Run(pd);
                Assert.Equal(Kit.Out(resident, "y", pr), Kit.Out(disk, "y", pd));
            }

            Assert.True(store.PredictsAllRanks, string.Join('\n', log));
            Assert.StartsWith("threads x32, 20000 us latency", store.ReaderName, StringComparison.Ordinal);
            Assert.True(store.Statistics.PredictedReads > 0, store.Statistics.ToString());
        }
    }

    [Fact]
    public void ChunkedPassesPredictTheirFirstChunkWithoutChangingTheOutput()
    {
        using var file = new FileWeights();
        var graph = BuildGraph(file, out var x, out long denseBytes);
        using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        using var fallback = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);
        // One pool of 128 slots (chunks of 32) for the 9 weights: a 48-row pass selects nearly all 64 experts of a layer and runs in chunks.
        using var store = new ExpertStore(cacheBytes: 1, ExpertReaders.CreateThreads(4)) { Gate = PredictionGate.Always };
        using var resident = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, null));
        using var disk = CompiledModel.Compile(graph, Options(device, fallback, denseBytes, store));
        const int Rows = 48;
        for (int step = 0; step < 4; step++)
        {
            Kit.Set(resident, x, Kit.Rand(Rows * Hidden, 200 + step));
            Kit.Set(disk, x, Kit.Rand(Rows * Hidden, 200 + step));
            var pr = Kit.P(Rows);
            var pd = Kit.P(Rows);
            resident.Run(pr);
            disk.Run(pd);
            Assert.Equal(Kit.Out(resident, "y", pr), Kit.Out(disk, "y", pd));
        }

        var stats = store.Statistics;
        Assert.Equal(4 * (Layers - 1), stats.Predictions);
        Assert.Equal(stats.Predictions, stats.ChunkPredictions);
        Assert.True(stats.PredictedReads > 0, stats.ToString());
        Assert.True(stats.PredictedUsed > 0, stats.ToString());
        Assert.True(stats.PredictedUsed <= stats.ReadAhead && stats.PredictedReads <= stats.Prefetched, stats.ToString());
    }

    [Fact]
    public void AdmissionByScoreTakesTheBestRanksUpToTheShare()
    {
        float[] row = [0.4f, 0.25f, 0.15f, 0.1f, 0.05f, 0.03f, 0.01f, 0.01f];
        Assert.Equal(5, new ExpertAdmission(0, 0).Ranks(row));
        Assert.Equal(3, new ExpertAdmission(3, 0).Ranks(row));
        Assert.Equal(8, ExpertAdmission.All.Ranks(row));
        Assert.Equal(1, new ExpertAdmission(int.MaxValue, 0.4f).Ranks(row));
        Assert.Equal(3, new ExpertAdmission(int.MaxValue, 0.75f).Ranks(row));
        Assert.Equal(4, new ExpertAdmission(4, 0.99f).Ranks(row));
        Assert.Equal(8, new ExpertAdmission(int.MaxValue, 1f).Ranks(row));
        Assert.Equal(1, new ExpertAdmission(0, 0).Ranks(1));
    }
}
