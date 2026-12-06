using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Placement by the bytes a device holds for a weight (#1576, <see cref="IComputeDevice.ResidentWeightBytes"/>): a device whose layout of a
/// weight is smaller than the stored bytes (CUDA's planar NVFP4_GS, #1269) takes more layers before the rest goes to the fallback, which
/// still counts the stored bytes; a pipeline of devices counts the largest answer; the footprint estimate counts the same (#1836). Simulated devices (nothing is compiled).
/// </summary>
public sealed class PlacementResidentWeightTests
{
    private const long MiB = 1L << 20;
    private const int Hidden = 512;
    private const int Layers = 4;

    /// <summary>One f32 [512, 512] weight (1 MiB) per layer.</summary>
    private static ComputeGraph BuildGraph()
    {
        var tg = new TestGraph();
        var h = tg.InF("x", TestGraph.T, Hidden);
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            h = tg.B.MatMul(h, tg.W($"w{layer}", DataType.F32, new Shape(Hidden, Hidden), new byte[16], zeroCopy: false));
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    private static PlacementOptions Options(params IComputeDevice[] gpus) => new()
    {
        Devices = [.. gpus.Select(g => new DeviceSlot { Device = g })],
        Fallback = new DeviceSlot { Device = new FakeDevice("cpu", DeviceKind.Cpu, 1L << 40, 1.0) },
        Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4 },
        DeviceReserveBytes = 0,
        SegmentReserveBytes = 0,
    };

    private static int OnDevices(PlacementPlan plan, int devices) => plan.GroupDevice.Count(kv => kv.Value < devices);

    [Fact]
    public void ADeviceHoldingSmallerWeightsTakesMoreLayers()
    {
        var graph = BuildGraph();
        long capacity = 3 * MiB + MiB / 4;

        using var stored = new FakeDevice("stored", DeviceKind.DiscreteGpu, capacity, 1.0);
        var storedPlan = PlacementPlanner.Plan(graph, Options(stored));
        Assert.Equal(3, OnDevices(storedPlan, 1));
        Assert.Equal(3 * MiB, storedPlan.BytesPerSlot[0]);

        using var repacked = new FakeDevice("repacked", DeviceKind.DiscreteGpu, capacity, 0.75);
        var plan = PlacementPlanner.Plan(graph, Options(repacked));
        Assert.Equal(Layers, OnDevices(plan, 1));
        Assert.Equal(3 * MiB, plan.BytesPerSlot[0]);
        Assert.Equal(capacity - 3 * MiB, plan.HeadroomPerSlot[0]);
    }

    [Fact]
    public void TheFallbackCountsTheStoredBytes()
    {
        var graph = BuildGraph();
        using var repacked = new FakeDevice("repacked", DeviceKind.DiscreteGpu, 3 * MiB / 2, 0.75);
        var plan = PlacementPlanner.Plan(graph, Options(repacked));

        // 1.5 MiB hold two layers at 0.75 MiB each; the other two go to the CPU at 1 MiB each.
        Assert.Equal(2, OnDevices(plan, 1));
        Assert.Equal(3 * MiB / 2, plan.BytesPerSlot[0]);
        Assert.Equal(2 * MiB, plan.BytesPerSlot[1]);
    }

    [Fact]
    public void APipelineCountsTheLargestAnswerOfItsDevices()
    {
        var graph = BuildGraph();
        using var repacked = new FakeDevice("repacked", DeviceKind.DiscreteGpu, 3 * MiB / 2, 0.75);
        using var stored = new FakeDevice("stored", DeviceKind.DiscreteGpu, 3 * MiB / 2, 1.0);
        var plan = PlacementPlanner.Plan(graph, Options(repacked, stored));

        // Every group counts its stored 1 MiB, so each device takes one layer.
        Assert.Equal(2, OnDevices(plan, 2));
        Assert.Equal(MiB, plan.BytesPerSlot[0]);
        Assert.Equal(MiB, plan.BytesPerSlot[1]);
    }

    [Fact]
    public void TheEstimateCountsTheBytesTheDevicesHold()
    {
        // #1836: the footprint FitDecoder / ResolveBatchTokens size the KV pool and the rows by counts the weights as the devices hold them.
        var graph = BuildGraph();
        var compile = new CompileOptions { MaxTokens = 4, ContextLength = 4 };
        using var repacked = new FakeDevice("repacked", DeviceKind.DiscreteGpu, 1L << 30, 0.75);
        using var stored = new FakeDevice("stored", DeviceKind.DiscreteGpu, 1L << 30, 1.0);

        Assert.Equal(Layers * MiB, PlacementPlanner.Estimate(graph, compile).WeightBytes);
        Assert.Equal(Layers * MiB, PlacementPlanner.Estimate(graph, compile, []).WeightBytes);
        Assert.Equal(Layers * MiB * 3 / 4, PlacementPlanner.Estimate(graph, compile, [new DeviceSlot { Device = repacked }]).WeightBytes);
        // A pipeline counts the largest answer of its devices, as Plan does.
        Assert.Equal(Layers * MiB, PlacementPlanner.Estimate(graph, compile, [new DeviceSlot { Device = repacked }, new DeviceSlot { Device = stored }]).WeightBytes);
    }

    /// <summary>A device of <paramref name="memory"/> bytes that holds each weight read only by MatMuls at <paramref name="resident"/> of its stored bytes.</summary>
    private sealed class FakeDevice(string name, DeviceKind kind, long memory, double resident) : IComputeDevice
    {
        public DeviceInfo Info { get; } = new() { Provider = "test", Index = 0, Name = name, Kind = kind, TotalMemory = memory };

        public long AvailableMemory => memory;

        public OpSupport Supports(Node node) => OpSupport.Yes;

        public long ResidentWeightBytes(Models.WeightInfo weight, IReadOnlyList<Node> readers, CompileOptions options)
            => readers.Count > 0 && readers.All(n => n.Op.Name == "MatMul") ? (long)(weight.ByteSize * resident) : weight.ByteSize;

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => throw new NotSupportedException();

        public void Dispose()
        {
        }
    }
}
