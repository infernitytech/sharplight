using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Routed experts placed on the CPU fallback with a streamed GPU compilation (<see cref="PlacementOptions.StreamExpertsMinRows"/>): large
/// batches run the experts on the GPU with their weights copied in and match the GPU-only compilation, small ones run on the CPU and match
/// the CPU-only compilation.
/// </summary>
public sealed class StreamedExpertsTests
{
    private const int Hidden = 64;
    private const int Experts = 8;
    private const int Slots = 2;
    private const int Inner = 128;
    private const int Layers = 3;
    private const long DenseBytes = Hidden * Hidden * sizeof(float);
    private const long ExpertBytes = 2L * Experts * Inner * Hidden * sizeof(float);
    private const int MinRows = 16;

    private static ComputeGraph BuildGraph(out Value x, out Value ids, out Value slotWeights)
    {
        var tg = new TG();
        x = tg.InF("x", TG.T, Hidden);
        ids = tg.In("ids", DataType.I32, TG.T, Slots);
        slotWeights = tg.InF("slot_weights", TG.T, Slots);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(Hidden * Hidden, layer, 0.1f), Hidden, Hidden));
            var slotWeightRows = tg.B.Reshape(slotWeights, 0, Slots, 1);
            var up = tg.B.Emit1("MatMulId", [h, tg.WF($"up{layer}", Rnd.F(Experts * Inner * Hidden, 10 + layer, 0.1f), Experts, Inner, Hidden), ids]);
            var act = tg.B.Mul(up, up);
            var down = tg.B.Emit1("MatMulId", [act, tg.WF($"down{layer}", Rnd.F(Experts * Hidden * Inner, 20 + layer, 0.1f), Experts, Hidden, Inner), ids]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeightRows), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    /// <summary>
    /// The layers of <see cref="BuildGraph"/> with a router of their own (a matmul, the top <see cref="Slots"/> experts, a softmax over them), so the
    /// expert ids and weights are values the GPU computes, and the expert banks in native memory (collected into <paramref name="mapped"/>).
    /// </summary>
    private static ComputeGraph BuildRoutedGraph(out Value x, List<NativeSource> mapped, int experts)
    {
        var tg = new TG();
        Value ExpertBank(string name, float[] data, params long[] dims)
        {
            var source = new NativeSource(data.Length * sizeof(float), (ptr, bytes) => System.Runtime.InteropServices.Marshal.Copy(data, 0, ptr, data.Length));
            mapped.Add(source);
            tg.Weights[name] = new Models.WeightInfo { Name = name, Type = DataType.F32, Shape = new Shape([.. dims.Select(d => (Dim)d)]), Source = source };
            return tg.B.Weight(name);
        }

        x = tg.InF("x", TG.T, Hidden);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(Hidden * Hidden, layer, 0.1f), Hidden, Hidden));
            var logits = tg.B.MatMul(h, tg.WF($"router{layer}", Rnd.F(experts * Hidden, 30 + layer, 1f), experts, Hidden));
            var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
            var ids = top[1];
            var slotWeightRows = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
            var up = tg.B.Emit1("MatMulId", [h, ExpertBank($"up{layer}", Rnd.F(experts * Inner * Hidden, 10 + layer, 0.1f), experts, Inner, Hidden), ids]);
            var act = tg.B.Mul(up, up);
            var down = tg.B.Emit1("MatMulId", [act, ExpertBank($"down{layer}", Rnd.F(experts * Hidden * Inner, 20 + layer, 0.1f), experts, Hidden, Inner), ids]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeightRows), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    private static CompileOptions Compile => new()
    {
        MaxTokens = 64,
        ContextLength = 64,
        DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot, DeviceFeatures.MatrixF16, DeviceFeatures.MatrixF16Small, DeviceFeatures.MatrixBF16, DeviceFeatures.LibraryGemm },
    };

    /// <summary>
    /// Small passes run the CPU layers' experts split: the GPU copies in the experts of its share of the slots (sparse compilation), the CPU
    /// computes the other slots; the sum matches the CPU-only compilation, whatever share the GPU takes.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void SplitExpertsMatchTheCpu(int rows)
    {
        Gpu.Require();
        var mapped = new List<NativeSource>();
        try
        {
            // Enough experts that a sparse pass copies few of them (four rows of two slots select at most a quarter of 32).
            const int experts = 32;
            const long expertBytes = 2L * experts * Inner * Hidden * sizeof(float);
            var graph = BuildRoutedGraph(out var x, mapped, experts);
            var split = new PlacementOptions
            {
                // The dense layers, the streaming memory, the sparse banks (a quarter layer) and a quarter layer more: some experts move to the CPU.
                Devices = [new DeviceSlot { Device = Gpu.Device!, MemoryLimit = Layers * DenseBytes + expertBytes + expertBytes / 2 + (128 << 10) }],
                Fallback = new DeviceSlot { Device = Gpu.Cpu },
                Compile = Compile,
                DeviceReserveBytes = 0,
                SegmentReserveBytes = 0,
                StreamExpertsMinRows = MinRows,
            };
            using var model = CompiledModel.Compile(graph, split);
            if (model.SparseSegmentCount == 0)
            {
                Assert.Skip("The device has no sparse expert compilation.");
            }

            using var cpu = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Gpu.Cpu }], Compile = Compile });
            var input = Rnd.F(rows * Hidden, 3);
            float[] Run(CompiledModel m)
            {
                m.SetInput(x, System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
                var p = new RunParameters();
                p.Symbols["T"] = rows;
                m.Run(p);
                var y = new float[rows * Hidden];
                m.GetOutput<float>("y", y);
                return y;
            }

            var expected = Run(cpu);
            // Several passes: the GPU's share of the slots moves between them, and each pass copies its experts over the previous ones.
            for (int pass = 0; pass < 4; pass++)
            {
                var actual = Run(model);
                for (int i = 0; i < actual.Length; i++)
                {
                    Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-3 + 1e-3 * Math.Abs(expected[i]), $"pass {pass} [{i}]: {actual[i]} vs the CPU's {expected[i]}");
                }
            }
        }
        finally
        {
            foreach (var source in mapped)
            {
                source.Dispose();
            }
        }
    }

    /// <summary>
    /// Expert banks larger than the device's largest allocation are split by output rows of every expert (#768: each piece stacks its rows of
    /// every expert, [E, rows, K], a source without one pointer); the pieces still read the router's ids, so the CPU layers get sparse
    /// compilations for small passes and streamed ones that copy only the selected experts for large passes (#991). Both copy each selected
    /// expert's rows from the mapped bank, and every pass matches the CPU-only compilation.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(20)]
    public void RowSplitExpertBanksStreamSelectedExperts(int rows)
    {
        Gpu.Require();
        RequireStreamedWeights();
        if (!Gpu.Device!.StreamsSelectedExperts)
        {
            Assert.Skip("The device copies no selected experts (no imported host memory).");
        }

        var mapped = new List<NativeSource>();
        try
        {
            const int experts = 32;
            const long bankBytes = (long)experts * Inner * Hidden * sizeof(float);
            const long limit = bankBytes / 2;
            const long expertBytes = 2 * bankBytes;
            var graph = BuildRoutedGraph(out var x, mapped, experts);
            using var device = OpenWithLargestAllocation(limit);
            if (device.LargestWeightBuffer != limit)
            {
                Assert.Skip("The device does not limit its weight buffers to the largest allocation.");
            }

            var split = new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device, MemoryLimit = Layers * DenseBytes + expertBytes + expertBytes / 2 + (128 << 10) }],
                Fallback = new DeviceSlot { Device = Gpu.Cpu },
                Compile = Compile,
                DeviceReserveBytes = 0,
                SegmentReserveBytes = 0,
                StreamExpertsMinRows = MinRows,
            };
            using var model = CompiledModel.Compile(graph, split);

            // Every bank is two pieces of half its rows of every expert, and the CPU layers have streamed and sparse compilations.
            var products = model.Plan.Segments.SelectMany(s => s.Nodes).Where(n => n.Op.Name == "MatMulId").ToList();
            Assert.Equal(2 * 2 * Layers, products.Count);
            Assert.All(products, n => Assert.Equal(new Shape(experts, n.Inputs[1].Shape[1].Fixed, n.Inputs[1].Shape[2].Fixed), n.Inputs[1].Shape));
            Assert.All(products, n => Assert.Equal(limit, n.Inputs[1].Weight!.ByteSize));
            Assert.DoesNotContain(model.Graph.Nodes, n => n.Op.Name == "Where");
            Assert.True(model.StreamedSegmentCount > 0, $"{model.StreamedSegmentCount} streamed segments");
            Assert.Equal(model.StreamedSegmentCount, model.SparseSegmentCount);

            using var cpu = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Gpu.Cpu }], Compile = Compile });
            float[] Run(CompiledModel m, float[] input)
            {
                m.SetInput(x, System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
                var p = new RunParameters();
                p.Symbols["T"] = rows;
                m.Run(p);
                var y = new float[rows * Hidden];
                m.GetOutput<float>("y", y);
                return y;
            }

            // Several passes with other inputs: other experts are selected, and each pass copies its experts over the previous ones.
            for (int pass = 0; pass < 4; pass++)
            {
                var input = Rnd.F(rows * Hidden, 3 + pass);
                var expected = Run(cpu, input);
                var actual = Run(model, input);
                for (int i = 0; i < actual.Length; i++)
                {
                    Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-3 + 1e-3 * Math.Abs(expected[i]), $"pass {pass} [{i}]: {actual[i]} vs the CPU's {expected[i]}");
                }
            }
        }
        finally
        {
            foreach (var source in mapped)
            {
                source.Dispose();
            }
        }
    }

    /// <summary>The device under test again, with sparse binding off and <paramref name="largest"/> bytes as its largest allocation.</summary>
    private static IComputeDevice OpenWithLargestAllocation(long largest)
    {
        var options = new DeviceOptions { UseCompilationCache = false };
        options.MemoryLimits.MaxAllocation = largest;
        options.DisabledFeatures.Add(DeviceFeatures.SparseBinding);
        return Gpu.Open(options);
    }

    /// <summary>
    /// Large passes over routed CPU layers copy only the experts they select into the streaming memory (the rest of the memory keeps the
    /// experts of earlier layers and passes) and match the GPU-only compilation, pass after pass with different routings. The first pass
    /// also covers the resident segment's copy at load, which the layers streamed before it overwrite: it must be copied again.
    /// </summary>
    [Fact]
    public void StreamedSelectedExpertsMatchTheGpu()
    {
        Gpu.Require();
        RequireStreamedWeights();
        var mapped = new List<NativeSource>();
        try
        {
            // Twenty rows of two slots select at most 40 of 96 experts.
            const int experts = 96;
            const int rows = 20;
            const long expertBytes = 2L * experts * Inner * Hidden * sizeof(float);
            const long routerBytes = experts * Hidden * sizeof(float);
            var graph = BuildRoutedGraph(out var x, mapped, experts);
            var split = new PlacementOptions
            {
                // The dense layers and routers, the streaming memory, the sparse banks and half a layer more: most experts move to the CPU.
                Devices = [new DeviceSlot { Device = Gpu.Device!, MemoryLimit = Layers * (DenseBytes + routerBytes) + expertBytes + expertBytes / 2 + (128 << 10) }],
                Fallback = new DeviceSlot { Device = Gpu.Cpu },
                Compile = Compile,
                DeviceReserveBytes = 0,
                SegmentReserveBytes = 0,
                StreamExpertsMinRows = MinRows,
            };
            using var model = CompiledModel.Compile(graph, split);
            Assert.True(model.StreamedSegmentCount >= 2, $"{model.StreamedSegmentCount} streamed segments");
            using var gpu = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Gpu.Device! }], Compile = Compile });
            float[] Run(CompiledModel m, float[] input)
            {
                m.SetInput(x, System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
                var p = new RunParameters();
                p.Symbols["T"] = rows;
                m.Run(p);
                var y = new float[rows * Hidden];
                m.GetOutput<float>("y", y);
                return y;
            }

            for (int pass = 0; pass < 4; pass++)
            {
                var input = Rnd.F(rows * Hidden, 3 + pass);
                var expected = Run(gpu, input);
                var actual = Run(model, input);
                for (int i = 0; i < actual.Length; i++)
                {
                    Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4 + 1e-4 * Math.Abs(expected[i]), $"pass {pass} [{i}]: {actual[i]} vs the GPU's {expected[i]}");
                }
            }
        }
        finally
        {
            foreach (var source in mapped)
            {
                source.Dispose();
            }
        }
    }

    /// <summary>
    /// Skips on devices whose compilations keep every weight (<see cref="IComputeDevice.StreamsWeights"/> false: Metal), where the
    /// planner makes no streamed segments (#294: the Metal kernel suite failed these with "0 streamed segments").
    /// </summary>
    private static void RequireStreamedWeights()
    {
        if (!Gpu.Device!.StreamsWeights)
        {
            Assert.Skip("The device does not stream weights.");
        }
    }

    [Theory]
    [InlineData(40, 1)]
    [InlineData(40, 2)]
    [InlineData(3, 1)]
    public void StreamedAndCpuExpertsMatchTheCpu(int rows, int buffers)
    {
        Gpu.Require();
        RequireStreamedWeights();
        var graph = BuildGraph(out var x, out var ids, out var slotWeights);
        var split = new PlacementOptions
        {
            // The dense layers, a quarter layer of experts beyond the streaming memories and the transfer buffers: some experts move to the CPU.
            Devices = [new DeviceSlot { Device = Gpu.Device!, MemoryLimit = Layers * DenseBytes + buffers * ExpertBytes + ExpertBytes / 4 + (128 << 10) }],
            Fallback = new DeviceSlot { Device = Gpu.Cpu },
            Compile = Compile,
            DeviceReserveBytes = 0,
        SegmentReserveBytes = 0,
            StreamExpertsMinRows = MinRows,
            StreamBuffers = buffers,
        };
        using var model = CompiledModel.Compile(graph, split);
        Assert.Contains(model.Plan.GroupDevice, kv => kv.Key.EndsWith(PlacementPlanner.ExpertGroupSuffix, StringComparison.Ordinal) && kv.Value == 1);
        Assert.All(Enumerable.Range(0, Layers), l => Assert.Equal(0, model.Plan.GroupDevice[$"layers.{l}"]));
        Assert.True(model.StreamedSegmentCount > 0);
        using var cpu = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Gpu.Cpu }], Compile = Compile });

        var input = Rnd.F(rows * Hidden, 3);
        var rowIds = Rnd.I(rows * Slots, 5, Experts);
        var weights = Rnd.Pos(rows * Slots, 7, 0.1f, 1f);
        float[] Run(CompiledModel m)
        {
            m.SetInput(x, System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            m.SetInput(ids, System.Runtime.InteropServices.MemoryMarshal.AsBytes(rowIds.AsSpan()));
            m.SetInput(slotWeights, System.Runtime.InteropServices.MemoryMarshal.AsBytes(weights.AsSpan()));
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var y = new float[rows * Hidden];
            m.GetOutput<float>("y", y);
            return y;
        }

        // The whole graph on the GPU: the streamed experts run the same kernels, so they match it closely; the GPU's grouped expert
        // products may round to f16 above 16 items, so the CPU comparison is looser there.
        using var gpu = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Gpu.Device! }], Compile = Compile });
        var cpuResult = Run(cpu);
        var gpuResult = Run(gpu);
        // Twice: the second pass copies the streamed weights into buffers the first one already used (with two memories, the second layer's
        // copy starts while the first runs).
        Run(model);
        var actual = Run(model);
        bool streamed = rows >= MinRows;
        for (int i = 0; i < actual.Length; i++)
        {
            float expected = streamed ? gpuResult[i] : cpuResult[i];
            Assert.True(Math.Abs(expected - actual[i]) <= 1e-4 + 1e-4 * Math.Abs(expected), $"rows={rows} [{i}]: {actual[i]} vs {expected}");
            Assert.True(Math.Abs(cpuResult[i] - actual[i]) <= 3e-2 + 3e-2 * Math.Abs(cpuResult[i]), $"rows={rows} [{i}]: {actual[i]} vs the CPU's {cpuResult[i]}");
        }
    }

    /// <summary>
    /// Routed experts on the CPU left on disk (<see cref="CompileOptions.DiskExperts"/>, the smallest cache): the router runs on the GPU, the CPU
    /// reads the selected experts from the file, and the outputs equal those of the same placement with resident experts (CPU experts for
    /// every pass: no streamed compilations, which the disk placement does not make either), for decode-sized and prefill-sized passes.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(40)]
    public void DiskExpertsMatchTheResidentExperts(int rows)
    {
        Gpu.Require();
        const int experts = 96;
        using var file = new Sharplight.Tests.FileWeights();
        var tg = new TG();
        Value ExpertBank(string name, float[] data, params long[] dims)
        {
            tg.Weights[name] = file.AddF32(name, data, dims);
            return tg.B.Weight(name);
        }

        var x = tg.InF("x", TG.T, Hidden);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(Hidden * Hidden, layer, 0.1f), Hidden, Hidden));
            var logits = tg.B.MatMul(h, tg.WF($"router{layer}", Rnd.F(experts * Hidden, 30 + layer, 1f), experts, Hidden));
            var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
            var ids = top[1];
            var slotWeightRows = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
            var gate = tg.B.Emit1("MatMulId", [h, ExpertBank($"gate{layer}", Rnd.F(experts * Inner * Hidden, 10 + layer, 0.1f), experts, Inner, Hidden), ids]);
            var up = tg.B.Emit1("MatMulId", [h, ExpertBank($"up{layer}", Rnd.F(experts * Inner * Hidden, 40 + layer, 0.1f), experts, Inner, Hidden), ids]);
            var act = tg.B.Mul(tg.B.Emit1("Silu", [gate]), up);
            var down = tg.B.Emit1("MatMulId", [act, ExpertBank($"down{layer}", Rnd.F(experts * Hidden * Inner, 20 + layer, 0.1f), experts, Hidden, Inner), ids]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeightRows), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        var graph = tg.B.Build();
        // Prefill of the disk layers on the CPU (round 13's placement): DiskExpertsStreamedForPrefillMatchTheResidentStreamedExperts covers the GPU's.
        using var store = new Sharplight.Runtime.Experts.ExpertStore(cacheBytes: 1, Sharplight.Runtime.Experts.ExpertReaders.CreateThreads(4)) { PrefillsOnDevices = false };
        PlacementOptions Placement(Sharplight.Runtime.Experts.ExpertStore? disk) => new()
        {
            // The dense layers and routers, and the transfer buffers only: every layer's experts go to the CPU.
            Devices = [new DeviceSlot { Device = Gpu.Device!, MemoryLimit = Layers * (DenseBytes + experts * Hidden * sizeof(float)) + (1280 << 10) }],
            Fallback = new DeviceSlot { Device = Gpu.Cpu },
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64, DisabledFeatures = Compile.DisabledFeatures, DiskExperts = disk },
            DeviceReserveBytes = 0,
            SegmentReserveBytes = 0,
            StreamExpertsMinRows = disk is null ? 0 : MinRows,
        };

        using var resident = CompiledModel.Compile(graph, Placement(null));
        using var disk = CompiledModel.Compile(graph, Placement(store));
        Assert.All(Enumerable.Range(0, Layers), l => Assert.Equal(1, disk.Plan.GroupDevice[$"layers.{l}{PlacementPlanner.ExpertGroupSuffix}"]));
        Assert.All(Enumerable.Range(0, Layers), l => Assert.Equal(0, disk.Plan.GroupDevice[$"layers.{l}"]));
        Assert.All(Enumerable.Range(0, Layers), l => Assert.Equal(0, resident.Plan.GroupDevice[$"layers.{l}"]));
        Assert.Equal(Layers, disk.Plan.DiskExpertGroups.Count);
        Assert.Equal(0, disk.StreamedSegmentCount);
        Assert.Equal(0, disk.SparseSegmentCount);   // small passes of disk layers run on the CPU alone

        var input = Rnd.F(rows * Hidden, 3);
        float[] Run(CompiledModel m)
        {
            m.SetInput(x, System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var y = new float[rows * Hidden];
            m.GetOutput<float>("y", y);
            return y;
        }

        var expected = Run(resident);
        for (int pass = 0; pass < 4; pass++)
        {
            Assert.Equal(expected, Run(disk));
        }

        var stats = store.Statistics;
        Assert.True(stats.Misses > 0 && stats.Hits + stats.ReadAhead > 0);
    }

    /// <summary>
    /// Routed experts on disk on a device that streams from the expert cache (<see cref="IComputeDevice.StreamsFromExpertCache"/>, #269): the
    /// placement keeps its streamed compilations (one per layer, past the next-layer predictions' CPU segments), prefill-sized passes copy their
    /// experts from the cache's slots into the whole bank a chunk at a time (the smallest cache: 64 slots per pool, chunks of 16 of the 96
    /// experts) and run on the GPU, and the outputs equal those of the same placement with resident experts bit for bit.
    /// </summary>
    [Theory]
    [InlineData(20)]
    [InlineData(48)]
    public void DiskExpertsStreamedForPrefillMatchTheResidentStreamedExperts(int rows)
    {
        Gpu.Require();
        if (!Gpu.Device!.StreamsFromExpertCache)
        {
            Assert.Skip("The device does not stream from the expert cache.");
        }

        const int experts = 96;
        using var file = new Sharplight.Tests.FileWeights();
        var tg = new TG();
        Value ExpertBank(string name, float[] data, params long[] dims)
        {
            tg.Weights[name] = file.AddF32(name, data, dims);
            return tg.B.Weight(name);
        }

        var x = tg.InF("x", TG.T, Hidden);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(Hidden * Hidden, layer, 0.1f), Hidden, Hidden));
            var logits = tg.B.MatMul(h, tg.WF($"router{layer}", Rnd.F(experts * Hidden, 30 + layer, 1f), experts, Hidden));
            var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
            var ids = top[1];
            var slotWeightRows = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
            var gate = tg.B.Emit1("MatMulId", [h, ExpertBank($"gate{layer}", Rnd.F(experts * Inner * Hidden, 10 + layer, 0.1f), experts, Inner, Hidden), ids]);
            var up = tg.B.Emit1("MatMulId", [h, ExpertBank($"up{layer}", Rnd.F(experts * Inner * Hidden, 40 + layer, 0.1f), experts, Inner, Hidden), ids]);
            var act = tg.B.Mul(tg.B.Emit1("Silu", [gate]), up);
            var down = tg.B.Emit1("MatMulId", [act, ExpertBank($"down{layer}", Rnd.F(experts * Hidden * Inner, 20 + layer, 0.1f), experts, Hidden, Inner), ids]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeightRows), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        var graph = tg.B.Build();
        using var store = new Sharplight.Runtime.Experts.ExpertStore(cacheBytes: 1, Sharplight.Runtime.Experts.ExpertReaders.CreateThreads(4));
        const long layerExperts = 3L * experts * Inner * Hidden * sizeof(float);
        PlacementOptions Placement(Sharplight.Runtime.Experts.ExpertStore? disk) => new()
        {
            // The dense layers and routers, the transfer buffers, the sparse banks and the streamed-weight memory (a layer's experts): every
            // layer's experts go to the CPU.
            Devices = [new DeviceSlot { Device = Gpu.Device!, MemoryLimit = Layers * (DenseBytes + experts * Hidden * sizeof(float)) + (1280 << 10) + layerExperts + (2 << 20) }],
            Fallback = new DeviceSlot { Device = Gpu.Cpu },
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64, DisabledFeatures = Compile.DisabledFeatures, DiskExperts = disk },
            DeviceReserveBytes = 0,
            SegmentReserveBytes = 0,
            StreamExpertsMinRows = MinRows,
        };

        using var resident = CompiledModel.Compile(graph, Placement(null));
        using var disk = CompiledModel.Compile(graph, Placement(store));
        Assert.All(Enumerable.Range(0, Layers), l => Assert.Equal(1, disk.Plan.GroupDevice[$"layers.{l}{PlacementPlanner.ExpertGroupSuffix}"]));
        Assert.All(Enumerable.Range(0, Layers), l => Assert.Equal(0, disk.Plan.GroupDevice[$"layers.{l}"]));
        Assert.Equal(resident.Plan.GroupDevice, disk.Plan.GroupDevice);
        Assert.Equal(Layers, disk.Plan.DiskExpertGroups.Count);
        Assert.Equal(Layers, resident.StreamedSegmentCount);
        Assert.Equal(Layers, disk.StreamedSegmentCount);
        Assert.Equal(0, disk.SparseSegmentCount);   // decode of disk layers on the CPU

        var input = Rnd.F(rows * Hidden, 3);
        float[] Run(CompiledModel m, int pass)
        {
            var data = input.Select(v => v + pass * 0.25f).ToArray();
            m.SetInput(x, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var y = new float[rows * Hidden];
            m.GetOutput<float>("y", y);
            return y;
        }

        // Several passes with other inputs: other experts each time, the banks refilled from the cache.
        for (int pass = 0; pass < 3; pass++)
        {
            Assert.Equal(Run(resident, pass), Run(disk, pass));
        }

        var stats = store.Statistics;
        Assert.True(stats.Misses + stats.ReadAhead > 0);
    }

    /// <summary>
    /// Streamed experts in an IQ format: the expert kernels read the format's lookup grid, a constant buffer the lowering synthesizes (no
    /// <see cref="Models.WeightInfo"/>), which the streamed compilation keeps resident like any constant. Prefill-sized passes match the
    /// GPU-only compilation (Hy4-flash's IQ2_XXS / IQ2_S experts with <c>--cpu-offload</c> failed to compile before, #126).
    /// </summary>
    [Fact]
    public void StreamedIqExpertsMatchTheGpu()
    {
        Gpu.Require();
        RequireStreamedWeights();
        const int hidden = 256;
        const int inner = 256;
        const int rows = 40;
        var type = DataType.IQ2_XXS;
        long denseBytes = (long)hidden * hidden * sizeof(float);
        long expertBytes = 2L * Experts * inner * hidden / type.BlockSize * type.BlockBytes;
        var tg = new TG();
        var x = tg.InF("x", TG.T, hidden);
        var ids = tg.In("ids", DataType.I32, TG.T, Slots);
        var slotWeights = tg.InF("slot_weights", TG.T, Slots);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, tg.WF($"dense{layer}", Rnd.F(hidden * hidden, layer, 0.05f), hidden, hidden));
            var up = tg.B.Emit1("MatMulId", [h, tg.RandW($"up{layer}", type, 0.05f, Experts, inner, hidden), ids]);
            var act = tg.B.Mul(up, up);
            var down = tg.B.Emit1("MatMulId", [act, tg.RandW($"down{layer}", type, 0.05f, Experts, hidden, inner), ids]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, tg.B.Reshape(slotWeights, 0, Slots, 1)), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, hidden));
        }

        tg.B.Output("y", h);
        var graph = tg.B.Build();
        var split = new PlacementOptions
        {
            // The dense layers, a quarter layer of experts beyond the streaming memory and the transfer buffers: some experts move to the CPU.
            Devices = [new DeviceSlot { Device = Gpu.Device!, MemoryLimit = Layers * denseBytes + expertBytes + expertBytes / 4 + (256 << 10) }],
            Fallback = new DeviceSlot { Device = Gpu.Cpu },
            Compile = Compile,
            DeviceReserveBytes = 0,
            SegmentReserveBytes = 0,
            StreamExpertsMinRows = MinRows,
        };
        using var model = CompiledModel.Compile(graph, split);
        Assert.True(model.StreamedSegmentCount > 0, $"{model.StreamedSegmentCount} streamed segments");
        using var gpu = CompiledModel.Compile(graph, new PlacementOptions { Devices = [new DeviceSlot { Device = Gpu.Device! }], Compile = Compile });

        var input = Rnd.F(rows * hidden, 3);
        var rowIds = Rnd.I(rows * Slots, 5, Experts);
        var weights = Rnd.Pos(rows * Slots, 7, 0.1f, 1f);
        float[] Run(CompiledModel m)
        {
            m.SetInput(x, System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            m.SetInput(ids, System.Runtime.InteropServices.MemoryMarshal.AsBytes(rowIds.AsSpan()));
            m.SetInput(slotWeights, System.Runtime.InteropServices.MemoryMarshal.AsBytes(weights.AsSpan()));
            var p = new RunParameters();
            p.Symbols["T"] = rows;
            m.Run(p);
            var y = new float[rows * hidden];
            m.GetOutput<float>("y", y);
            return y;
        }

        var expected = Run(gpu);
        Run(model);
        var actual = Run(model);
        for (int i = 0; i < actual.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4 + 1e-4 * Math.Abs(expected[i]), $"[{i}]: {actual[i]} vs the GPU's {expected[i]}");
        }
    }
}
