using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Fit;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// Fit plans on unified memory (#1263): the host's free pages come and go with other applications and the file cache, while the GPU's
/// stable budget (Metal's working set, <see cref="DeviceMemoryInfo.StableAvailable"/>) does not, so the verdict follows the budget and a
/// model that needs reclaimed memory is <see cref="FitReport.IsTight"/> instead of <see cref="FitVerdict.DoesNotFit"/> / <see cref="FitVerdict.NeedsOffload"/>.
/// </summary>
public sealed class UnifiedMemoryFitTests
{
    private const long GiB = 1L << 30;

    /// <summary>A 16 GB Mac: about 11 GiB GPU working set.</summary>
    private const long WorkingSet = 11 * GiB;

    private const long Ram = 16 * GiB;

    /// <summary>Gemma 4 12B Q4_0 (6.5 GB weights) with its KV cache and activations.</summary>
    private static readonly ModelFootprint s_model = new(6 * GiB + GiB / 2, GiB, GiB / 2);

    [Fact]
    public void Verdict_StaysFits_WhateverTheHostsFreeMemory_UnopenedAndOpened()
    {
        long hostFree = 0;
        var gpu = Device("metal", 0, "Apple GPU", DeviceKind.IntegratedGpu, WorkingSet);
        var metal = new ListedProvider("metal", [gpu], info => new SharedMemoryDevice(info, () => Opened(hostFree)), _ => Unopened(hostFree));
        var cpu = new ListedProvider("cpu", [Device("cpu", 0, "CPU", DeviceKind.Cpu, Ram)], memory: _ => new(Ram, Ram, Ram - hostFree, 0, true));
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog([metal, cpu]));
        services.AddSharplightHosting(_ => { });
        using var provider = services.BuildServiceProvider();
        var manager = provider.GetRequiredService<IModelHostManager>();

        foreach (bool open in new[] { false, true })
        {
            if (open)
            {
                manager.Devices.Open(manager.Devices.Devices.First(device => device.Id == "metal:0"));
            }

            foreach (long free in new[] { GiB / 2, 2 * GiB, 5 * GiB, 9 * GiB, 14 * GiB })
            {
                hostFree = free;
                foreach (var placement in new FitPlacement[] { new() { Device = "metal:0", CpuOffload = true }, new() { Device = "auto" },
                    new() { Device = "metal:0", MemoryMode = FitMemoryMode.Available } })
                {
                    var report = manager.PlanFit(s_model, placement);
                    var fit = Assert.Single(report.Devices);
                    Assert.Equal("metal:0", fit.Device.Id);
                    Assert.Equal(FitVerdict.Fits, report.Verdict);
                    Assert.Equal(WorkingSet - GiB, fit.AvailableBytes);
                    // Tight while less than the model (plus the 1 GiB reserve) is free at the moment.
                    Assert.Equal(free - GiB < s_model.Total, report.IsTight);
                    Assert.Equal(Math.Max(0, Math.Min(free, WorkingSet) - GiB), fit.FreeNowBytes);
                }
            }
        }
    }

    [Fact]
    public void ADeviceThatReportsItsOwnReserve_KeepsThatFree_InFitPlansAndStatus()
    {
        // #1333: Metal on unified memory reports a 512 MiB placement reserve (#1297); with no configured reserve the host plans with it, so a
        // model needing 10.25 GiB fits the 11 GiB working set (the flat 1 GiB left 10 GiB), unopened and opened, also through auto.
        var gpu = Device("metal", 0, "Apple GPU", DeviceKind.IntegratedGpu, WorkingSet) with { PlacementReserveBytes = GiB / 2 };
        var metal = new ListedProvider("metal", [gpu], info => new SharedMemoryDevice(info, () => Opened(14 * GiB)), _ => Unopened(14 * GiB));
        var cpu = new ListedProvider("cpu", [Device("cpu", 0, "CPU", DeviceKind.Cpu, Ram)], memory: _ => new(Ram, Ram, 2 * GiB, 0, true));
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog([metal, cpu]));
        services.AddSharplightHosting(_ => { });
        using var provider = services.BuildServiceProvider();
        var manager = provider.GetRequiredService<IModelHostManager>();
        var model = new ModelFootprint(9 * GiB, GiB, GiB / 4);

        foreach (bool open in new[] { false, true })
        {
            if (open)
            {
                manager.Devices.Open(manager.Devices.Devices.First(device => device.Id == "metal:0"));
            }

            foreach (var placement in new FitPlacement[] { new() { Device = "metal:0" }, new() { Device = "auto" } })
            {
                var report = manager.PlanFit(model, placement);
                var fit = Assert.Single(report.Devices);
                Assert.Equal("metal:0", fit.Device.Id);
                Assert.Equal(FitVerdict.Fits, report.Verdict);
                Assert.Equal(GiB / 2, fit.ReserveBytes);
                Assert.Equal(WorkingSet - GiB / 2, fit.AvailableBytes);
            }

            var status = manager.GetStatus();
            Assert.Null(status.ReserveBytes);
            Assert.Equal(GiB / 2, status.Devices.Single(device => device.Id == "metal:0").ReserveBytes);
            Assert.Equal(GiB, status.Devices.Single(device => device.Id == "cpu:0").ReserveBytes);
        }
    }

    [Fact]
    public void ModelLargerThanTheBudget_StillNeedsOffload()
    {
        // 9 GiB free right now, and a 12 GiB model: more than the working set, whatever is free.
        var gpu = new DeviceMemory("metal:0", "Apple GPU", true, WorkingSet, 9 * GiB, true) { StableFreeBytes = WorkingSet };
        var system = new DeviceMemory("cpu:0", "CPU", false, Ram, 9 * GiB, true);
        var report = FitPlanner.Plan(new FitQuery
        {
            Footprint = new ModelFootprint(11 * GiB, GiB, GiB / 2),
            Targets = [gpu],
            SystemMemory = system,
            ReserveBytes = GiB,
            CpuOffload = true,
        });
        Assert.Equal(FitVerdict.NeedsOffload, report.Verdict);
        Assert.Equal(WorkingSet - GiB, report.Devices[0].AvailableBytes);
    }

    [Fact]
    public void WithoutAStableBudget_TheFreeMemoryDecides()
    {
        // Discrete GPUs report no stable figure: the free memory stays the bound, and nothing is tight.
        var gpu = new DeviceMemory("cuda:0", "GPU", true, 24 * GiB, 6 * GiB, true, 20 * GiB);
        Assert.Equal(6 * GiB, gpu.PlanningFreeBytes);
        var report = FitPlanner.Plan(new FitQuery { Footprint = s_model, Targets = [gpu], ReserveBytes = GiB });
        Assert.Equal(FitVerdict.DoesNotFit, report.Verdict);
        Assert.False(report.IsTight);

        // A stable figure below the free one never lowers it.
        Assert.Equal(6 * GiB, (gpu with { StableFreeBytes = 2 * GiB }).PlanningFreeBytes);
    }

    /// <summary>What <c>MetalProvider.QueryMemory</c> reports with nothing allocated: available bounded by the host, the working set as the stable figure.</summary>
    private static DeviceMemoryInfo Unopened(long hostFree)
    {
        long available = Math.Min(WorkingSet, hostFree);
        return new DeviceMemoryInfo(WorkingSet, WorkingSet, WorkingSet - available, 0, true) { StableAvailable = WorkingSet };
    }

    /// <summary>What an opened <c>MetalDevice</c> reports with nothing allocated.</summary>
    private static DeviceMemoryInfo Opened(long hostFree)
    {
        long available = Math.Min(WorkingSet, hostFree);
        return new DeviceMemoryInfo(WorkingSet, available, 0, 0, true) { StableAvailable = WorkingSet };
    }

    private static DeviceInfo Device(string provider, int index, string name, DeviceKind kind, long total) =>
        new() { Provider = provider, Index = index, Name = name, Kind = kind, TotalMemory = total };

    /// <summary>A Metal-like opened device: placements fill the working set, the reported free memory follows the host.</summary>
    private sealed class SharedMemoryDevice(DeviceInfo info, Func<DeviceMemoryInfo> memory) : IComputeDevice
    {
        public DeviceInfo Info => info;

        public long AvailableMemory => WorkingSet;

        public DeviceMemoryInfo GetMemoryInfo() => memory();

        public OpSupport Supports(Sharplight.Graph.Node node) => throw new NotSupportedException();

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => throw new NotSupportedException();

        public void Dispose()
        {
        }
    }
}
