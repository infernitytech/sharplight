using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Placement on a CPU slot whose weights come from memory-mapped files (#154): the CPU uses them in place, so they are reclaimable page cache
/// and count against the physical memory, not against the available memory (MemAvailable); copies still count against the available memory.
/// </summary>
public sealed class PlacementMappedWeightTests
{
    private const int Hidden = 32;
    private const int Layers = 4;

    /// <summary>Available memory of the CPU device: less than the model's 16 KiB of weights.</summary>
    private const long Budget = 6 * 1024;

    private static ComputeGraph BuildGraph(bool mapped, out Value x)
    {
        var tg = new TestGraph();
        x = tg.InF("x", TestGraph.T, Hidden);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            using var _ = tg.B.Group($"layers.{layer}");
            var data = System.Runtime.InteropServices.MemoryMarshal.AsBytes(Kit.Rand(Hidden * Hidden, layer).AsSpan()).ToArray();
            var w = tg.W($"w{layer}", DataType.F32, new Shape(Hidden, Hidden), data, zeroCopy: mapped);
            h = tg.B.MatMul(h, w);
        }

        tg.B.Output("y", h);
        return tg.B.Build();
    }

    private static PlacementOptions Options(IComputeDevice cpu, long? memoryLimit = null) => new()
    {
        Devices = [new DeviceSlot { Device = cpu, MemoryLimit = memoryLimit }],
        Compile = new CompileOptions { MaxTokens = 2, ContextLength = 2 },
        DeviceReserveBytes = 0,
    };

    [Fact]
    public void MappedWeights_LargerThanTheAvailableMemory_FitTheCpu_AndThePlanWarnsThatDecodePages()
    {
        var graph = BuildGraph(mapped: true, out var x);
        using var cpu = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0], new DeviceOptions { MemoryBudget = Budget });
        Assert.True(cpu.UsesMappedWeightsInPlace);
        Assert.Equal(Budget, cpu.AvailableMemory);

        var options = Options(cpu);
        var plan = PlacementPlanner.Plan(graph, options);

        Assert.All(plan.GroupDevice.Values, slot => Assert.Equal(0, slot));
        long weights = Layers * Hidden * Hidden * 4L;
        Assert.Equal(weights - Budget, plan.PagedBytesPerSlot[0]);
        Assert.Contains("memory-mapped weights exceed the available memory", plan.Describe(), StringComparison.Ordinal);

        using var model = CompiledModel.Compile(graph, options);
        using var whole = Kit.Compile(graph);
        float[] input = Kit.Rand(Hidden, 3);
        float[] Run(CompiledModel m)
        {
            Kit.Set(m, x, input);
            var p = Kit.P(1);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        Kit.AssertClose(Run(whole), Run(model));
    }

    [Fact]
    public void MappedWeights_WithinTheAvailableMemory_AreNotReportedAsPaged()
    {
        var graph = BuildGraph(mapped: true, out _);
        using var cpu = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0], new DeviceOptions { MemoryBudget = 64 * 1024 });

        var plan = PlacementPlanner.Plan(graph, Options(cpu));

        Assert.Empty(plan.PagedBytesPerSlot);
        Assert.DoesNotContain("memory-mapped", plan.Describe(), StringComparison.Ordinal);
    }

    [Fact]
    public void CopiedWeights_StillCountAgainstTheAvailableMemory()
    {
        var graph = BuildGraph(mapped: false, out _);
        using var cpu = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0], new DeviceOptions { MemoryBudget = Budget });

        var e = Assert.Throws<InsufficientMemoryException>(() => PlacementPlanner.Plan(graph, Options(cpu)));
        Assert.Contains("Model does not fit", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AMemoryLimit_CapsMappedWeightsToo()
    {
        var graph = BuildGraph(mapped: true, out _);
        using var cpu = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0]);

        Assert.Throws<InsufficientMemoryException>(() => PlacementPlanner.Plan(graph, Options(cpu, memoryLimit: Budget)));
    }
}
