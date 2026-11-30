using Sharplight.Hosting.Fit;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Fit;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;

namespace Sharplight.Studio.Tests;

/// <summary>
/// An integrated (unified-memory) GPU next to a discrete one is not part of the split over every GPU nor of the GPU memory the Hub filter and
/// the verified catalog rate models against: its memory is system memory (#411). It stays selectable on its own.
/// </summary>
public sealed class IntegratedGpuSplitTests
{
    private const long GiB = 1L << 30;

    private static readonly ComputeDeviceOption s_discrete = FakeRuntime.Gpu with { Id = "vulkan:1", Name = "Discrete GPU" };

    private static readonly ComputeDeviceOption s_second = FakeRuntime.Gpu with { Id = "vulkan:2", Name = "Second GPU" };

    private static readonly ComputeDeviceOption s_integrated = FakeRuntime.Gpu with { Id = "vulkan:0", Name = "iGPU", TotalMemory = 32 * GiB, IsUnified = true };

    private static DeviceMemory Memory(ComputeDeviceOption gpu, long usable) => new(gpu.Id, gpu.Name, true, usable, usable, true);

    private static DeviceMemory SystemMemory => new(FakeRuntime.Cpu.Id, FakeRuntime.Cpu.Name, false, 64 * GiB, 48 * GiB, true);

    [Fact]
    public void SplitCandidates_LeaveTheIntegratedGpuOut_WhenADiscreteOneIsListedAfterIt()
    {
        var integrated = FakeGpuProvider.Gpu("vulkan", "FFFF", "AMD", "AMD RADV RAPHAEL_MENDOCINO") with { Kind = DeviceKind.IntegratedGpu, TotalMemory = 32L << 30 };
        var vulkan = new FakeGpuProvider("vulkan", [integrated, FakeGpuProvider.Gpu("vulkan", ProviderFixtures.VulkanUuid, index: 1)]);
        var cpu = new FakeGpuProvider("cpu", [new DeviceInfo { Provider = "cpu", Index = 0, Name = "CPU", Kind = DeviceKind.Cpu }]);
        var selector = new DeviceProviderSelector(DeviceCatalog.Discover(new ExecutionProviderCatalog([vulkan, cpu])));

        Assert.Equal(2, selector.Gpus.Count);
        var candidates = ComputeDeviceOption.SplitCandidates(selector.Gpus.Select(gpu => gpu.Effective));
        Assert.Equal(["vulkan:1"], candidates.Select(gpu => gpu.Id));
    }

    [Fact]
    public void SplitCandidates_KeepEveryDiscreteGpu_AndIntegratedOnesWhenThereIsNoOther()
    {
        Assert.Equal(["vulkan:1", "vulkan:2"], ComputeDeviceOption.SplitCandidates([s_integrated, s_discrete, s_second]).Select(gpu => gpu.Id));
        var other = s_integrated with { Id = "vulkan:3" };
        Assert.Equal(["vulkan:0", "vulkan:3"], ComputeDeviceOption.SplitCandidates([s_integrated, other, FakeRuntime.Cpu]).Select(gpu => gpu.Id));

        var split = ComputeDeviceOption.AllGpus(ComputeDeviceOption.SplitCandidates([s_integrated, s_discrete, s_second]));
        Assert.Equal(["vulkan:1", "vulkan:2"], split.SplitIds!);
        Assert.Equal("All GPUs (2, split)", split.Name);
        Assert.Equal(32 * GiB, split.TotalMemory);
    }

    [Fact]
    public void GpuBytes_DoNotCountTheIntegratedGpu_NextToADiscreteOne()
    {
        using var services = new TestServices();
        services.Runtime.Devices = [s_discrete, s_integrated, FakeRuntime.Cpu];
        var advisor = FitAdvisor.For(services.Services);
        Assert.Equal(16 * GiB, advisor.GpuBytes([Memory(s_discrete, 16 * GiB), Memory(s_integrated, 30 * GiB), SystemMemory]));

        // Only an integrated GPU: it is the GPU.
        services.Runtime.Devices = [s_integrated, FakeRuntime.Cpu];
        Assert.Equal(30 * GiB, advisor.GpuBytes([Memory(s_integrated, 30 * GiB), SystemMemory]));
    }

    [Fact]
    public void GpuBytes_AddUpTheSplitsGpus_Only()
    {
        using var services = new TestServices();
        services.Runtime.Devices = [s_discrete, s_second, s_integrated, ComputeDeviceOption.AllGpus([s_discrete, s_second]), FakeRuntime.Cpu];
        var advisor = FitAdvisor.For(services.Services);
        Assert.Equal(28 * GiB, advisor.GpuBytes([Memory(s_discrete, 16 * GiB), Memory(s_second, 12 * GiB), Memory(s_integrated, 30 * GiB), SystemMemory]));
    }

    [Fact]
    public void SplitPlan_PutsLayersOnTheSplitsGpus_NotOnTheIntegratedOne()
    {
        using var services = new TestServices();
        var split = ComputeDeviceOption.AllGpus([s_discrete, s_second]);
        services.Runtime.Devices = [s_discrete, s_second, s_integrated, split, FakeRuntime.Cpu];
        var advisor = FitAdvisor.For(services.Services);
        IReadOnlyList<DeviceMemory> memory = [Memory(s_discrete, 16 * GiB), Memory(s_second, 16 * GiB), Memory(s_integrated, 30 * GiB), SystemMemory];

        var report = advisor.Plan(new ModelFootprint(20 * GiB, 2 * GiB, GiB), new LoadSettings { DeviceId = split.Id }, memory);

        Assert.Equal(["vulkan:1", "vulkan:2"], report.Devices.Select(device => device.Device.Id));
    }
}
