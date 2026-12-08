using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// One GPU listed by two providers (#1754: CUDA's dashed GUID and Vulkan's hex spelling of the same UUID) is one physical device: automatic
/// placement compares it once under the provider registered first, and a placement naming both uses it once.
/// </summary>
public sealed class PhysicalDeviceTests
{
    private const long GiB = 1L << 30;
    private const string CudaSpelling = "01234567-89ab-cdef-0123-456789abcdef";
    private const string VulkanSpelling = "0123456789ABCDEF0123456789ABCDEF";

    [Fact]
    public void PhysicalDevices_ListEachGpuOnce_UnderTheFirstRegisteredProvider()
    {
        using var inventory = Inventory(
            new ListedProvider("cuda", [Gpu("cuda", 0, CudaSpelling)]),
            new ListedProvider("vulkan", [Gpu("vulkan", 0, VulkanSpelling), Gpu("vulkan", 1, "FEDCBA9876543210FEDCBA9876543210")]),
            new ListedProvider("cpu", [new DeviceInfo { Provider = "cpu", Index = 0, Name = "CPU", Kind = DeviceKind.Cpu }]));

        Assert.Equal(["cuda:0", "vulkan:0", "vulkan:1", "cpu:0"], inventory.Devices.Select(device => device.Id));
        Assert.Equal(["cuda:0", "vulkan:1", "cpu:0"], inventory.PhysicalDevices.Select(device => device.Id));
        Assert.True(inventory.IsAlias(inventory.Devices[1]));
        Assert.False(inventory.IsAlias(inventory.Devices[0]));
        Assert.False(inventory.IsAlias(inventory.Devices[2]));
        // Explicit ids still name the alias.
        Assert.Equal("vulkan:0", Assert.Single(inventory.Resolve("vulkan:0"))?.Id);
    }

    [Fact]
    public void PhysicalDevices_KeepDevicesWithAnAllZeroUuidApart()
    {
        const string zero = "00000000000000000000000000000000";
        using var inventory = Inventory(new ListedProvider("vulkan", [Gpu("vulkan", 0, VulkanSpelling), Gpu("vulkan", 1, zero), Gpu("vulkan", 2, zero)]));

        Assert.Equal(["vulkan:0", "vulkan:1", "vulkan:2"], inventory.PhysicalDevices.Select(device => device.Id));
        Assert.DoesNotContain(inventory.Devices, inventory.IsAlias);
    }

    [Fact]
    public void ChooseAuto_ComparesTheSharedGpuOnce()
    {
        // The alias would report the same free memory; with more than the other provider's view it must still not be chosen.
        var cuda = new ListedProvider("cuda", [Gpu("cuda", 0, CudaSpelling)], info => new FakeMemoryDevice(info, Memory(24 * GiB, 10 * GiB)));
        var vulkan = new ListedProvider("vulkan", [Gpu("vulkan", 0, VulkanSpelling)], info => new FakeMemoryDevice(info, Memory(24 * GiB, 12 * GiB)));
        using var inventory = Inventory(cuda, vulkan);

        Assert.Equal("cuda:0", inventory.ChooseAuto(GiB).Id);
        Assert.Empty(vulkan.Opened);
    }

    [Fact]
    public void PlanFit_AutoAndExplicitPairs_CountTheSharedGpuOnce()
    {
        var cuda = new ListedProvider("cuda", [Gpu("cuda", 0, CudaSpelling)], memory: _ => Memory(24 * GiB, 10 * GiB));
        var vulkan = new ListedProvider("vulkan", [Gpu("vulkan", 0, VulkanSpelling)], memory: _ => Memory(24 * GiB, 12 * GiB));
        using var services = Services(cuda, vulkan);
        var manager = services.GetRequiredService<IModelHostManager>();
        var footprint = new ModelFootprint(8 * GiB, 0, 0);

        Assert.Equal("cuda:0", Assert.Single(manager.PlanFit(footprint, new() { Device = "auto" }).Devices).Device.Id);
        Assert.Equal("cuda:0", Assert.Single(manager.PlanFit(footprint, new() { Device = "cuda:0,vulkan:0" }).Devices).Device.Id);
        Assert.Equal("cuda:0", Assert.Single(manager.PlanFit(footprint, new() { Device = "auto,vulkan:0" }).Devices).Device.Id);
    }

    [Fact]
    public void Placement_NamingOneGpuThroughTwoProviders_UsesItOnce()
    {
        var cuda = new ListedProvider("cuda", [Gpu("cuda", 0, CudaSpelling)], info => new FakeMemoryDevice(info, Memory(24 * GiB, 10 * GiB)));
        var vulkan = new ListedProvider("vulkan", [Gpu("vulkan", 0, VulkanSpelling)], info => new FakeMemoryDevice(info, Memory(24 * GiB, 12 * GiB)));
        using var services = Services(cuda, vulkan);
        var policy = services.GetRequiredService<IModelPlacementPolicy>();
        var settings = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.gguf", Device = "cuda:0,vulkan:0" }, new HostedModelTuning());

        var placement = policy.Place(settings, 8 * GiB);

        Assert.Equal("cuda", Assert.Single(placement.Devices).Device.Info.Provider);
        Assert.Empty(vulkan.Opened);
    }

    private static ServiceProvider Services(params IExecutionProvider[] providers)
    {
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog(providers));
        services.AddSharplightHosting(_ => { });
        return services.BuildServiceProvider();
    }

    private static DeviceInventory Inventory(params IExecutionProvider[] providers) =>
        new(new ExecutionProviderCatalog(providers), Options.Create(new SharplightHostingOptions()));

    private static DeviceInfo Gpu(string provider, int index, string uuid) =>
        new() { Provider = provider, Index = index, Name = "NVIDIA RTX PRO 6000", Kind = DeviceKind.DiscreteGpu, TotalMemory = 24 * GiB, Uuid = uuid };

    private static DeviceMemoryInfo Memory(long total, long free) => new(total, total, total - free, 0, true);
}
