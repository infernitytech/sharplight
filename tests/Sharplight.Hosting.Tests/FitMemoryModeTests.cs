using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Fit;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// <see cref="IModelHostManager.PlanFit(ModelFootprint, FitPlacement?)"/> against devices nobody opened yet: their live free memory comes from the provider
/// (<see cref="IExecutionProvider.QueryMemory"/>), and <see cref="FitMemoryMode.Available"/> counts only that, not the installed memory (#642).
/// </summary>
public sealed class FitMemoryModeTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void UnopenedCpu_FreeMemoryIsTheLiveFigure_NotTheInstalledRam()
    {
        using var services = Services(cpuTotal: 64 * GiB, cpuFree: 8 * GiB);
        var manager = services.GetRequiredService<IModelHostManager>();

        var installed = manager.PlanFit(new ModelFootprint(16 * GiB, 0, 0), new() { Device = "cpu" });
        var cpu = Assert.Single(installed.Devices);
        Assert.Equal(8 * GiB, cpu.Device.FreeBytes);
        Assert.Equal(64 * GiB, cpu.Device.UsableBytes);
        Assert.Equal(FitVerdict.DoesNotFit, installed.Verdict);

        var available = manager.PlanFit(new ModelFootprint(16 * GiB, 0, 0), new() { Device = "cpu", MemoryMode = FitMemoryMode.Available });
        cpu = Assert.Single(available.Devices);
        Assert.Equal(FitMemoryMode.Available, cpu.Device.Mode);
        Assert.Equal(8 * GiB, cpu.Device.UsableBytes);

        Assert.Equal(FitVerdict.Fits, manager.PlanFit(new ModelFootprint(4 * GiB, 0, 0), new() { Device = "cpu", MemoryMode = FitMemoryMode.Available }).Verdict);
    }

    [Fact]
    public void Auto_InAvailableMode_SkipsAGpuWhoseMemoryOtherApplicationsHold()
    {
        // The discrete GPU has 24 GB, 20 of them held by another application; the integrated one has 16 GB free.
        using var services = Services(cpuTotal: 64 * GiB, cpuFree: 32 * GiB, discreteFree: 4 * GiB);
        var manager = services.GetRequiredService<IModelHostManager>();
        var footprint = new ModelFootprint(8 * GiB, 0, 0);

        Assert.Equal("vulkan:0", Assert.Single(manager.PlanFit(footprint, new() { Device = "auto" }).Devices).Device.Id);
        var available = manager.PlanFit(footprint, new() { Device = "auto", MemoryMode = FitMemoryMode.Available });
        Assert.Equal("vulkan:1", Assert.Single(available.Devices).Device.Id);
        Assert.Equal(FitVerdict.Fits, available.Verdict);
    }

    [Fact]
    public void HostOption_SetsTheDefaultMode()
    {
        using var services = Services(cpuTotal: 64 * GiB, cpuFree: 8 * GiB, mode: FitMemoryMode.Available);
        var manager = services.GetRequiredService<IModelHostManager>();

        var cpu = Assert.Single(manager.PlanFit(new ModelFootprint(GiB, 0, 0), new() { Device = "cpu" }).Devices);
        Assert.Equal(8 * GiB, cpu.Device.UsableBytes);
        cpu = Assert.Single(manager.PlanFit(new ModelFootprint(GiB, 0, 0), new() { Device = "cpu", MemoryMode = FitMemoryMode.Installed }).Devices);
        Assert.Equal(64 * GiB, cpu.Device.UsableBytes);
    }

    [Fact]
    public void Status_ShowsUnopenedDevicesWithTheirLiveFreeMemory()
    {
        using var services = Services(cpuTotal: 64 * GiB, cpuFree: 8 * GiB);
        var status = services.GetRequiredService<IModelHostManager>().GetStatus();

        var cpu = status.Devices.Single(device => device.Id == "cpu:0");
        Assert.Equal(8 * GiB, cpu.FreeBytes);
        Assert.False(cpu.IsOpen);
    }

    [Fact]
    public void DeviceMemory_UsableBytesFollowsTheMode()
    {
        var memory = new DeviceMemory("cuda:0", "GPU", true, 24 * GiB, 4 * GiB, true, 20 * GiB);

        Assert.Equal(20 * GiB, memory.UsableBytes);
        Assert.Equal(4 * GiB, memory.In(FitMemoryMode.Available).UsableBytes);
        Assert.Equal(20 * GiB, memory.In(FitMemoryMode.Available).In(FitMemoryMode.Installed).UsableBytes);
    }

    [Fact]
    public void AvailableMode_WithUnknownFreeMemory_SaysSoOncePerDevice()
    {
        var log = new List<string>();
        using var services = Services(cpuTotal: 64 * GiB, cpuFree: 8 * GiB, log: log.Add);
        var manager = services.GetRequiredService<IModelHostManager>();

        // vulkan:1 has no live figures; cpu:0 has.
        var footprint = new ModelFootprint(GiB, 0, 0);
        manager.PlanFit(footprint, new() { Device = "vulkan:1" });
        Assert.Empty(log);
        var report = manager.PlanFit(footprint, new() { Device = "vulkan:1", MemoryMode = FitMemoryMode.Available });
        manager.PlanFit(footprint, new() { Device = "vulkan:1", MemoryMode = FitMemoryMode.Available });
        manager.PlanFit(footprint, new() { Device = "cpu", MemoryMode = FitMemoryMode.Available });

        var device = Assert.Single(report.Devices).Device;
        Assert.True(device.IsFreeUnknown);
        Assert.Equal(16 * GiB, device.UsableBytes);
        Assert.Contains("vulkan:1", Assert.Single(log));
    }

    [Fact]
    public void OpenedUnifiedMemoryDevice_FreeIsTheReportedFigure_CapacityThePlacementFigure()
    {
        // A Metal-like device after its first load (#801): 2 GiB of ours, the reported free memory bounded by the host's (4 GiB), while
        // placements may still fill the 12 GiB working set (AvailableMemory 10 GiB).
        var gpu = Device("metal", 0, "Apple GPU", DeviceKind.IntegratedGpu, 12 * GiB);
        var reported = new DeviceMemoryInfo(12 * GiB, 6 * GiB, 2 * GiB, 2 * GiB, true);
        var metal = new ListedProvider("metal", [gpu], info => new UnifiedMemoryDevice(info, reported, 10 * GiB), _ => Live(12 * GiB, 4 * GiB));
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog([metal]));
        services.AddSharplightHosting(_ => { });
        using var provider = services.BuildServiceProvider();
        var manager = provider.GetRequiredService<IModelHostManager>();
        var footprint = new ModelFootprint(8 * GiB, 0, 0);
        var before = Assert.Single(manager.PlanFit(footprint, new() { Device = "metal:0" }).Devices).Device;

        manager.Devices.Open(manager.Devices.Devices[0]);
        var installed = Assert.Single(manager.PlanFit(footprint, new() { Device = "metal:0" }).Devices).Device;
        Assert.Equal(4 * GiB, installed.FreeBytes);
        Assert.Equal(before.UsableBytes, installed.UsableBytes);
        Assert.Equal(12 * GiB, installed.UsableBytes);
        Assert.Equal(4 * GiB, Assert.Single(manager.PlanFit(footprint, new() { Device = "metal:0", MemoryMode = FitMemoryMode.Available }).Devices).Device.UsableBytes);
    }

    /// <summary>A device whose placement figure (<see cref="IComputeDevice.AvailableMemory"/>) exceeds its reported free memory.</summary>
    private sealed class UnifiedMemoryDevice(DeviceInfo info, DeviceMemoryInfo memory, long placement) : IComputeDevice
    {
        public DeviceInfo Info => info;

        public long AvailableMemory => placement;

        public DeviceMemoryInfo GetMemoryInfo() => memory;

        public OpSupport Supports(Sharplight.Graph.Node node) => throw new NotSupportedException();

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => throw new NotSupportedException();

        public void Dispose()
        {
        }
    }

    private static ServiceProvider Services(long cpuTotal, long cpuFree, long? discreteFree = null, FitMemoryMode mode = FitMemoryMode.Installed,
        Action<string>? log = null)
    {
        var gpus = new ListedProvider("vulkan",
            [Device("vulkan", 0, "Discrete GPU", DeviceKind.DiscreteGpu, 24 * GiB), Device("vulkan", 1, "Integrated GPU", DeviceKind.IntegratedGpu, 16 * GiB)],
            memory: device => device.Index == 0 && discreteFree is { } free ? Live(24 * GiB, free) : null);
        var cpu = new ListedProvider("cpu", [Device("cpu", 0, "CPU", DeviceKind.Cpu, cpuTotal)], memory: _ => Live(cpuTotal, cpuFree));
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog([gpus, cpu]));
        services.AddSharplightHosting(options =>
        {
            options.FitMemory = mode;
            options.Log = log;
        });
        return services.BuildServiceProvider();
    }

    private static DeviceMemoryInfo Live(long total, long free) => new(total, total, total - free, 0, true);

    private static DeviceInfo Device(string provider, int index, string name, DeviceKind kind, long total) =>
        new() { Provider = provider, Index = index, Name = name, Kind = kind, TotalMemory = total };
}
