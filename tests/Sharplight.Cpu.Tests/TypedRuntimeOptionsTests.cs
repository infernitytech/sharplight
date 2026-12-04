using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>Per-model / per-deployment switches promoted from feature toggles to typed options (#493).</summary>
[Collection(CpuThreadsCollection.Name)]
public sealed class TypedRuntimeOptionsTests
{
    [Fact]
    public void DeviceOptionsThreadsSetTheCpuKernelThreads()
    {
        int before = CpuParallel.Threads;
        try
        {
            var provider = new CpuProvider();
            using var device = provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions { Threads = 3 });
            Assert.Equal(3, CpuParallel.Threads);
            Assert.Throws<ArgumentOutOfRangeException>(() => provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions { Threads = 0 }));
        }
        finally
        {
            CpuParallel.Threads = before;
        }
    }

    [Fact]
    public void SegmentTimingIsACompileOption()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_SEGMENT_TIMING") is { Length: > 0 }, "SHARPLIGHT_SEGMENT_TIMING overrides the option");
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, 8);
        tg.B.Output("y", tg.B.Unary("Neg", x));
        var graph = tg.B.Build();
        PlacementOptions Placement(bool timing) => new()
        {
            Devices = [new DeviceSlot { Device = Kit.Device }],
            Compile = new CompileOptions { MaxTokens = 4, ContextLength = 4, SegmentTiming = timing },
            DeviceReserveBytes = 0,
        };

        using var plain = CompiledModel.Compile(graph, Placement(false));
        using var timed = CompiledModel.Compile(graph, Placement(true));
        foreach (var m in new[] { plain, timed })
        {
            Kit.Set(m, x, Kit.Rand(8, 1));
            m.Run(Kit.P(1));
        }

        Assert.Null(plain.TakeSegmentTimings());
        Assert.Contains("segment", timed.TakeSegmentTimings());
    }

    [Fact]
    public void LoadOptionsReachTheExpertStore()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_EXPERT_READ_DEPTH") is { Length: > 0 }, "SHARPLIGHT_EXPERT_READ_DEPTH overrides the option");
        var options = new Tasks.TaskLoadOptions
        {
            Devices = [new DeviceSlot { Device = Kit.Device }],
            Fallback = new DeviceSlot { Device = Kit.Device },
            Experts = { OnDisk = true, ReadDepth = 3, PredictionLayers = 2 },
        };
        using var store = Runtime.Experts.ExpertStore.ForLoad(options);
        Assert.NotNull(store);
        Assert.Equal(3, store.ReadDepth);
        Assert.Equal(2, store.PredictionLayers);
        Assert.False(Runtime.Experts.ExpertReadTuning.ChoosesDepthFor(store.ReadDepth));

        options.Experts.PredictionLayers = 3;
        Assert.Throws<ArgumentOutOfRangeException>(() => Runtime.Experts.ExpertStore.ForLoad(options));
    }

    [Fact]
    public void LoadOptionsMatrixPrecisionIsOverriddenByTheToggleOnly()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_MATRIX_PRECISION") is { Length: > 0 }, "SHARPLIGHT_MATRIX_PRECISION overrides the option");
        Assert.Equal(MatrixPrecision.Full, new Tasks.TaskLoadOptions { MatrixPrecision = MatrixPrecision.Full }.CompileMatrixPrecision());
        Assert.Equal(MatrixPrecision.Strict, new Tasks.TaskLoadOptions().CompileMatrixPrecision());
    }
}
