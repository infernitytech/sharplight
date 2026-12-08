using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The streamed-weight memory that the streamed segments of a graph share on a device (<see cref="IStreamedSegment"/>): every streamed
/// segment runs while the memory holds its own weights. Simulated devices (nothing is computed) whose streamed segments copy on a worker
/// that may finish a copy nobody waited for as late as possible.
/// </summary>
public sealed class StreamedWeightMemoryTests
{
    private const long MiB = 1L << 20;
    private const int Hidden = 1024;
    private const int Inner = 2048;
    private const int Experts = 4;
    private const int Slots = 2;
    private const int Layers = 3;
    private const int MinRows = 16;
    private const long LayerExperts = 2L * Experts * Inner * Hidden * sizeof(float);

    /// <summary>Layers of a 4 MiB dense product and two 32 MiB banks of routed experts (ids and slot weights are inputs).</summary>
    private static ComputeGraph BuildGraph(out Value x, out Value ids, out Value slotWeights)
    {
        var tg = new TestGraph();
        x = tg.InF("x", TestGraph.T, Hidden);
        ids = tg.In("ids", DataType.I32, TestGraph.T, Slots);
        slotWeights = tg.InF("slot_weights", TestGraph.T, Slots);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, Weight(tg, $"dense{layer}", Hidden, Hidden));
            var up = tg.B.Emit1("MatMulId", [h, Weight(tg, $"up{layer}", Experts, Inner, Hidden), ids]);
            var down = tg.B.Emit1("MatMulId", [tg.B.Mul(up, up), Weight(tg, $"down{layer}", Experts, Hidden, Inner), ids]);
            var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, tg.B.Reshape(slotWeights, 0, Slots, 1)), 0, 2, 1)]);
            h = tg.B.Add(h, tg.B.Reshape(summed, 0, Hidden));
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    /// <summary>An f32 weight of the given shape whose data is never read: a few bytes behind a hidden address.</summary>
    private static Value Weight(TestGraph tg, string name, params long[] dims)
        => tg.W(name, DataType.F32, new Shape(dims.Select(d => (Dim)d)), new byte[16], zeroCopy: false);

    /// <summary>
    /// The copy made at load for the last streamed segment of a memory (its weights stay there for decode) is not consumed before the first
    /// prompt pass copies the first layer in: the pass ends it before that copy starts. On a provider that copies on worker threads it
    /// otherwise finished after the first layer's copy, and the first layer ran on the last layer's experts (#2322: Vulkan,
    /// DiskExpertStreamingTests' resident model on MoltenVK).
    /// </summary>
    [Fact]
    public void ACopyNoExecutionConsumedEndsBeforeAnotherSegmentTakesTheMemory()
    {
        var graph = BuildGraph(out var x, out var ids, out var slotWeights);
        using var gpu = new StreamingGpu();
        using var cpu = new IdleCpu();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = gpu, MemoryLimit = (Layers * 4 * MiB) + LayerExperts + (8 * MiB) }],
            Fallback = new DeviceSlot { Device = cpu },
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64 },
            DeviceReserveBytes = 0,
            SegmentReserveBytes = 0,
            StreamExpertsMinRows = MinRows,
        });
        Assert.InRange(model.StreamedSegmentCount, Layers, 2 * Layers);
        Assert.Equal(model.StreamedSegmentCount, gpu.Streamed.Count);
        // The load started the last layer's copy and nothing waited for it.
        Assert.Single(gpu.Streamed, s => s.Copying);

        const int Rows = 40;
        for (int pass = 0; pass < 3; pass++)
        {
            model.SetInput(x, new byte[Rows * Hidden * sizeof(float)]);
            model.SetInput(ids, new byte[Rows * Slots * sizeof(int)]);
            model.SetInput(slotWeights, new byte[Rows * Slots * sizeof(float)]);
            var parameters = new RunParameters();
            parameters.Symbols["T"] = Rows;
            model.Run(parameters);
        }

        Assert.Equal(3 * gpu.Streamed.Count, gpu.Executions);
        Assert.Empty(gpu.Violations);
    }

    /// <summary>
    /// A simulated GPU that streams weights: the streamed segments of a memory (<see cref="CompileOptions.StreamBuffer"/>) record which
    /// segment's weights it holds when each of them runs.
    /// </summary>
    private sealed class StreamingGpu : IComputeDevice
    {
        public DeviceInfo Info { get; } = new() { Provider = "test", Index = 0, Name = "streaming GPU", Kind = DeviceKind.DiscreteGpu, TotalMemory = 1L << 40 };

        public long AvailableMemory => 1L << 40;

        public bool StreamsWeights => true;

        public List<StreamedSegment> Streamed { get; } = [];

        public List<string> Violations { get; } = [];

        public int Executions { get; set; }

        /// <summary>The segment whose weights each streamed-weight memory holds.</summary>
        public Dictionary<int, StreamedSegment> Holds { get; } = [];

        public OpSupport Supports(Node node) => OpSupport.Yes;

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
        {
            if (!options.StreamWeights)
            {
                return new IdleSegment(segment);
            }

            var streamed = new StreamedSegment(this, segment, options.StreamBuffer);
            Streamed.Add(streamed);
            return streamed;
        }

        public void Dispose()
        {
        }
    }

    /// <summary>A CPU fallback whose segments run nothing.</summary>
    private sealed class IdleCpu : IComputeDevice
    {
        public DeviceInfo Info { get; } = new() { Provider = "test", Index = 1, Name = "idle CPU", Kind = DeviceKind.Cpu, TotalMemory = 1L << 40 };

        public long AvailableMemory => 1L << 40;

        public OpSupport Supports(Node node) => OpSupport.Yes;

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => new IdleSegment(segment);

        public void Dispose()
        {
        }
    }

    /// <summary>A compiled segment that runs nothing.</summary>
    private class IdleSegment(GraphSegment segment) : ICompiledSegment
    {
        public GraphSegment Segment => segment;

        public long DeviceMemoryBytes => 0;

        public void SetInput(Value value, ReadOnlySpan<byte> data)
        {
        }

        public virtual void Execute(RunParameters parameters)
        {
        }

        public void GetOutput(Value value, Span<byte> destination) => destination.Clear();

        public void ResetState()
        {
        }

        public void Dispose()
        {
        }
    }

    /// <summary>
    /// A streamed segment whose copies run on a worker: a copy lands when the segment's execution waits for it. One that no execution
    /// consumed and nobody discarded (<see cref="WeightsResident"/> false) lands as late as it can, after the copy of the next segment
    /// that runs on the memory.
    /// </summary>
    private sealed class StreamedSegment(StreamingGpu device, GraphSegment segment, int memory) : IdleSegment(segment), IStreamedSegment
    {
        private bool _resident;

        /// <summary>A copy was started and has not landed.</summary>
        public bool Copying { get; private set; }

        public bool WeightsResident
        {
            get => _resident;
            set
            {
                _resident = value;
                if (!value)
                {
                    Copying = false;
                }
            }
        }

        public void BeginStreaming()
        {
            if (!WeightsResident)
            {
                Copying = true;
            }
        }

        public override void Execute(RunParameters parameters)
        {
            device.Executions++;
            if (Copying || !WeightsResident)
            {
                Copying = false;
                device.Holds[memory] = this;
            }

            foreach (var other in device.Streamed.Where(s => s != this && s.Copying && s.Memory == memory))
            {
                other.Copying = false;
                device.Holds[memory] = other;
            }

            if (device.Holds.GetValueOrDefault(memory) != this)
            {
                device.Violations.Add($"segment {Segment.Index} ran on the weights of segment {device.Holds.GetValueOrDefault(memory)?.Segment.Index}");
            }
        }

        private int Memory => memory;
    }
}
