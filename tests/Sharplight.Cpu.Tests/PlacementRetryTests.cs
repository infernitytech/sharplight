using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="CompiledModel.Compile"/> after a device ran out of memory (#585): the next placement keeps free what the plan's estimate missed,
/// the headroom it thought it left plus what the rest of the plan still lacked, so it moves more experts to the fallback instead of placing
/// the same groups again; weights the compiled segments already hold do not count as lacking. Simulated devices that only count bytes
/// (nothing is run), with MiB-sized expert banks so that the retry's margins do not dominate.
/// </summary>
public sealed class PlacementRetryTests
{
    private const long MiB = 1L << 20;
    private const int Hidden = 1024;
    private const int Inner = 8192;
    private const int Experts = 4;
    private const int Slots = 2;
    /// <summary>Layers of a 4 MiB dense weight and two 128 MiB expert banks.</summary>
    private const int Layers = 6;

    /// <summary>
    /// Layers of a dense product and routed experts, then a 64 MiB output head (so the experts of the first layers go to the fallback
    /// first); with <paramref name="sharedBytes"/> the first layer and the head also read one weight of that size (as a tied embedding).
    /// </summary>
    private static ComputeGraph BuildGraph(long sharedBytes = 0)
    {
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, Hidden);
        var ids = tg.In("ids", DataType.I32, TestGraph.T, Slots);
        var slotWeights = tg.InF("slot_weights", TestGraph.T, Slots);
        Value? shared = sharedBytes > 0 ? Weight(tg, "shared", sharedBytes / (Hidden * sizeof(float)), Hidden) : null;
        Value Shared(Value h) => shared is null ? h : tg.B.Add(h, tg.B.Emit1("ReduceSum", [tg.B.MatMul(h, shared)]));
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, Weight(tg, $"dense{layer}", Hidden, Hidden));
            if (layer == 0)
            {
                h = Shared(h);
            }

            var slotWeightRows = tg.B.Reshape(slotWeights, 0, Slots, 1);
            var up = tg.B.Emit1("MatMulId", [h, Weight(tg, $"up{layer}", Experts, Inner, Hidden), ids]);
            var act = tg.B.Mul(up, up);
            var down = tg.B.Emit1("MatMulId", [act, Weight(tg, $"down{layer}", Experts, Hidden, Inner), ids]);
            var weighted = tg.B.Mul(down, slotWeightRows);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(weighted, 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        using (tg.B.Group("head"))
        {
            h = tg.B.MatMul(Shared(h), Weight(tg, "head", 16 * Hidden, Hidden));
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    /// <summary>An f32 weight of the given shape whose data is never read (the devices only count bytes): a few bytes behind a hidden address.</summary>
    private static Value Weight(TestGraph tg, string name, params long[] dims)
        => tg.W(name, DataType.F32, new Shape(dims.Select(d => (Dim)d)), new byte[16], zeroCopy: false);

    private static PlacementOptions Options(IComputeDevice gpu, IComputeDevice cpu) => new()
    {
        Devices = [new DeviceSlot { Device = gpu }],
        Fallback = new DeviceSlot { Device = cpu },
        Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4 },
        DeviceReserveBytes = 0,
        SegmentReserveBytes = 0,
        StreamExpertsMinRows = 0,
    };

    private static int MovedExperts(PlacementPlan plan)
        => plan.GroupDevice.Count(kv => kv.Value == 1 && kv.Key.EndsWith(PlacementPlanner.ExpertGroupSuffix, StringComparison.Ordinal));

    /// <summary>
    /// The GPU needs memory the plan does not count (kernel code the driver loads with the first segment, as CUDA's 0.6 GiB for Hy4-flash):
    /// the first placement moves layer 0's experts and leaves 250 MiB of headroom, the largest segment then holds all but 2 MiB and the
    /// first layer's 4 MiB do not fit. Keeping only the lack free (34 MiB + 64 per attempt) placed the same groups again until the third
    /// retry (Hy4-flash: 105 MiB per attempt against 744 MiB of headroom, the load failed); with the headroom the first retry moves one more
    /// layer of experts and fits.
    /// </summary>
    [Fact]
    public void RetryKeepsTheHeadroomOfTheFailedPlanFree()
    {
        var graph = BuildGraph();
        long capacity = 1618 * MiB;
        using var gpu = new MeteredGpu(capacity, firstCompileCost: 252 * MiB);
        using var cpu = new CountingCpu();
        var options = Options(gpu, cpu);

        var first = PlacementPlanner.Plan(graph, options);
        Assert.Equal(1, first.GroupDevice[$"layers.0{PlacementPlanner.ExpertGroupSuffix}"]);
        Assert.Equal(1, MovedExperts(first));
        Assert.InRange(first.HeadroomPerSlot[0], 245 * MiB, 250 * MiB);

        using var model = CompiledModel.Compile(graph, options);

        Assert.Equal(1, gpu.Failures);
        Assert.Equal(2, MovedExperts(model.Plan));
        Assert.True(gpu.Held <= capacity, $"{gpu.Held / MiB} MiB held on a {capacity / MiB} MiB device");
    }

    /// <summary>
    /// A weight the largest segment holds and a later segment reads again takes no new memory: the lack after running out of memory counts
    /// it once (Hy4-flash on Vulkan: a 34 GiB weight counted again made the retry keep 38 GiB free and place 32 of 79 GiB on the GPU). Here
    /// counting the 512 MiB weight again moved three layers of experts instead of two.
    /// </summary>
    [Fact]
    public void RetryDoesNotCountWeightsTheCompiledSegmentsHold()
    {
        var graph = BuildGraph(sharedBytes: 512 * MiB);
        long capacity = 2130 * MiB;
        using var gpu = new MeteredGpu(capacity, firstCompileCost: 252 * MiB);
        using var cpu = new CountingCpu();
        var options = Options(gpu, cpu);

        var first = PlacementPlanner.Plan(graph, options);
        Assert.Equal(1, MovedExperts(first));
        // The first layer's segment and the largest (with the head) both read the shared weight.
        Assert.Equal(2, first.Segments.Count(s => s.DeviceSlot == 0 && s.Nodes.Any(n => n.Inputs.Any(v => v.Weight?.Name == "shared"))));

        using var model = CompiledModel.Compile(graph, options);

        Assert.Equal(1, gpu.Failures);
        Assert.Equal(2, MovedExperts(model.Plan));
        Assert.True(gpu.Held <= capacity, $"{gpu.Held / MiB} MiB held on a {capacity / MiB} MiB device");
    }

    /// <summary>
    /// Another process takes 252 MiB while the model compiles and keeps them: the next placement reads the smaller available memory, so the
    /// headroom is not kept free again on top of it (that moved three layers of experts instead of two).
    /// </summary>
    [Fact]
    public void RetryDoesNotKeepMemoryOtherProcessesTookFreeTwice()
    {
        var graph = BuildGraph();
        long capacity = 1618 * MiB;
        using var gpu = new MeteredGpu(capacity, firstCompileCost: 0, takenByOthers: 252 * MiB);
        using var cpu = new CountingCpu();
        var options = Options(gpu, cpu);

        using var model = CompiledModel.Compile(graph, options);

        Assert.Equal(1, gpu.Failures);
        Assert.Equal(2, MovedExperts(model.Plan));
        Assert.True(gpu.Held + gpu.TakenByOthers <= capacity, $"{gpu.Held / MiB} MiB held and {gpu.TakenByOthers / MiB} MiB taken on a {capacity / MiB} MiB device");
    }

    /// <summary>
    /// A simulated GPU of <paramref name="capacity"/> bytes: a compiled segment holds its weights (each once per device, as shared weight
    /// buffers) and the first one also <paramref name="firstCompileCost"/> bytes the placement does not count; a weight that does not fit
    /// throws <see cref="DeviceOutOfMemoryException"/>, the segment then holding nothing. With <paramref name="takenByOthers"/> another
    /// process takes that many bytes when the first segment compiles and keeps them.
    /// </summary>
    private sealed class MeteredGpu(long capacity, long firstCompileCost, long takenByOthers = 0) : IComputeDevice
    {
        private readonly Dictionary<Models.WeightInfo, int> _weights = [];
        private int _live;

        public long Held { get; private set; }

        public long TakenByOthers { get; private set; }

        public int Failures { get; private set; }

        public DeviceInfo Info { get; } = new() { Provider = "test", Index = 0, Name = "metered GPU", Kind = DeviceKind.DiscreteGpu, TotalMemory = capacity };

        public long AvailableMemory => Math.Max(0, capacity - Held - TakenByOthers);

        public OpSupport Supports(Node node) => OpSupport.Yes;

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
        {
            var weights = segment.Nodes.SelectMany(n => n.Inputs).Select(v => v.Weight).OfType<Models.WeightInfo>().Distinct().ToList();
            if (_live == 0)
            {
                TakenByOthers = takenByOthers;
            }

            long added = _live == 0 ? firstCompileCost : 0;
            foreach (var w in weights.Where(w => !_weights.ContainsKey(w)))
            {
                // Buffer by buffer, as the providers allocate: the one that does not fit fails, the ones before it are freed.
                if (Held + TakenByOthers + added + w.ByteSize > capacity)
                {
                    Failures++;
                    throw new DeviceOutOfMemoryException(Info.Name, $"weight buffer {w.Name}", w.ByteSize, $"held {Held / MiB} MiB of {capacity / MiB} MiB");
                }

                added += w.ByteSize;
            }

            Held += added;
            _live++;
            foreach (var w in weights)
            {
                _weights[w] = _weights.GetValueOrDefault(w) + 1;
            }

            return new CountedSegment(segment, () =>
            {
                foreach (var w in weights)
                {
                    if (--_weights[w] == 0)
                    {
                        _weights.Remove(w);
                        Held -= w.ByteSize;
                    }
                }

                if (--_live == 0)
                {
                    Held -= firstCompileCost;
                }
            });
        }

        public void Dispose()
        {
        }
    }

    /// <summary>A CPU fallback with plenty of memory whose segments hold nothing.</summary>
    private sealed class CountingCpu : IComputeDevice
    {
        public DeviceInfo Info { get; } = new() { Provider = "test", Index = 1, Name = "counting CPU", Kind = DeviceKind.Cpu, TotalMemory = 1L << 40 };

        public long AvailableMemory => 1L << 40;

        public OpSupport Supports(Node node) => OpSupport.Yes;

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => new CountedSegment(segment, () => { });

        public void Dispose()
        {
        }
    }

    /// <summary>A compiled segment that runs nothing and calls <paramref name="release"/> once when disposed.</summary>
    private sealed class CountedSegment(GraphSegment segment, Action release) : ICompiledSegment
    {
        private bool _disposed;

        public GraphSegment Segment => segment;

        public long DeviceMemoryBytes => 0;

        public void SetInput(Value value, ReadOnlySpan<byte> data)
        {
        }

        public void Execute(RunParameters parameters)
        {
        }

        public void GetOutput(Value value, Span<byte> destination) => destination.Clear();

        public void ResetState()
        {
        }

        public void Dispose()
        {
            if (!_disposed)
            {
                _disposed = true;
                release();
            }
        }
    }
}
