using Microsoft.Extensions.DependencyInjection;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// <c>auto</c> on a machine whose Vulkan loader lists an integrated GPU first, with more (shared) memory than the discrete one: RADV on a
/// Ryzen desktop reports a third of its system memory as device-local (#407).
/// </summary>
public sealed class AutoPlacementTests
{
    private const long Gib = 1L << 30;

    [Fact]
    public void ADiscreteGpuWins_ThoughTheIntegratedOneHasMoreFreeMemory_AndTheIntegratedOneStaysClosed()
    {
        using var machine = new Machine(discreteFree: 22 * Gib);

        Assert.Equal(1, machine.Place(10 * Gib));
        Assert.Equal([1], machine.Vulkan.Opened);
        Assert.Equal("vulkan:1", machine.Plan(10 * Gib));
    }

    [Fact]
    public void AModelTooBigForTheDiscreteGpu_LandsOnTheIntegratedOneThatHoldsIt()
    {
        using var machine = new Machine(discreteFree: 22 * Gib);

        Assert.Equal(0, machine.Place(28 * Gib));
        Assert.Equal("vulkan:0", machine.Plan(28 * Gib));
    }

    [Fact]
    public void WithCpuOffload_ATooBigModelStaysOnTheDiscreteGpu()
    {
        using var machine = new Machine(discreteFree: 22 * Gib);

        Assert.Equal(1, machine.Place(28 * Gib, offload: true));
        Assert.Equal("vulkan:1", machine.Plan(28 * Gib, offload: true));
    }

    [Fact]
    public void AModelThatFitsNowhere_IsSentToTheDiscreteGpu()
    {
        using var machine = new Machine(discreteFree: 22 * Gib);

        Assert.Equal(1, machine.Place(200 * Gib));
        Assert.Equal("vulkan:1", machine.Plan(200 * Gib));
    }

    [Fact]
    public void MemoryOfOwnModels_CountsForTheDiscreteGpu_OtherApplicationsMemoryDoesNot()
    {
        using var own = new Machine(discreteFree: 2 * Gib, discreteOurs: 20 * Gib);
        using var others = new Machine(discreteFree: 2 * Gib);

        Assert.Equal(1, own.Place(10 * Gib));
        Assert.Equal("vulkan:1", own.Plan(10 * Gib));
        Assert.Equal(0, others.Place(10 * Gib));
    }

    [Fact]
    public void AmongDiscreteGpus_OneWhereTheModelFitsNowThenTheMostFreeMemoryWins()
    {
        using var machine = new Machine(discreteFree: 8 * Gib, secondFree: 16 * Gib);

        Assert.Equal(2, machine.Place(10 * Gib));
        Assert.Equal(2, machine.Place(1 * Gib));
    }

    /// <summary>An iGPU (0) with 32 GiB free, a 24 GiB discrete GPU (1), optionally a second one (2), and the CPU.</summary>
    private sealed class Machine : IDisposable
    {
        private readonly ServiceProvider _services;

        public Machine(long discreteFree, long discreteOurs = 0, long? secondFree = null)
        {
            List<DeviceInfo> gpus = [Device("vulkan", 0, DeviceKind.IntegratedGpu, 32 * Gib), Device("vulkan", 1, DeviceKind.DiscreteGpu, 24 * Gib)];
            if (secondFree is not null)
            {
                gpus.Add(Device("vulkan", 2, DeviceKind.DiscreteGpu, 24 * Gib));
            }

            Vulkan = new ListedProvider("vulkan", gpus, info => new FakeMemoryDevice(info, info.Index switch
            {
                0 => new DeviceMemoryInfo(32 * Gib, 32 * Gib, 0, 0, true),
                1 => new DeviceMemoryInfo(24 * Gib, discreteFree + discreteOurs, discreteOurs, discreteOurs, true),
                _ => new DeviceMemoryInfo(24 * Gib, secondFree!.Value, 0, 0, true),
            }));
            var cpu = new ListedProvider("cpu", [Device("cpu", 0, DeviceKind.Cpu, 64 * Gib)],
                info => new FakeMemoryDevice(info, new DeviceMemoryInfo(64 * Gib, 64 * Gib, 0, 0, true)));
            var services = new ServiceCollection();
            services.AddSingleton(new ExecutionProviderCatalog([Vulkan, cpu]));
            services.AddSharplightHosting(options => options.ReserveBytes = Gib);
            _services = services.BuildServiceProvider();
        }

        public ListedProvider Vulkan { get; }

        /// <summary>The index of the GPU an <c>auto</c> model is placed on.</summary>
        public int Place(long bytes, bool offload = false)
        {
            var settings = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.gguf", CpuOffload = offload }, new HostedModelTuning());
            var placement = _services.GetRequiredService<IModelPlacementPolicy>().Place(settings, bytes);
            Assert.Equal(offload, placement.Fallback is not null);
            return Assert.Single(placement.Devices).Device.Info.Index;
        }

        /// <summary>The id of the device the fit estimate of an <c>auto</c> model names.</summary>
        public string Plan(long bytes, bool offload = false)
            => _services.GetRequiredService<IModelHostManager>().PlanFit(new ModelFootprint(bytes, 0, 0), new() { Device = "auto", CpuOffload = offload }).Devices[0].Device.Id;

        public void Dispose() => _services.Dispose();

        private static DeviceInfo Device(string provider, int index, DeviceKind kind, long memory) =>
            new() { Provider = provider, Index = index, Name = $"{kind} {index}", Kind = kind, TotalMemory = memory };
    }
}
