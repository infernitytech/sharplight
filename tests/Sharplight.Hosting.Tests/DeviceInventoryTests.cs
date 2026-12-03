using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Sharplight.Runtime;
using Sharplight.Storage;

namespace Sharplight.Hosting.Tests;

public sealed class DeviceInventoryTests
{
    [Fact]
    public void Cpu_PrefersTheCpuProviderOverASoftwareVulkanDevice()
    {
        using var inventory = Inventory(
            new ListedProvider("vulkan", [Device("vulkan", 0, "NVIDIA GeForce RTX 4090", DeviceKind.DiscreteGpu), Device("vulkan", 1, "llvmpipe (LLVM 22.1.8, 256 bits)", DeviceKind.Cpu)]),
            new ListedProvider("cpu", [Device("cpu", 0, "AMD Ryzen 9 7950X", DeviceKind.Cpu)]));

        Assert.Equal("cpu:0", inventory.Cpu?.Id);
        Assert.Equal("cpu:0", Assert.Single(inventory.Resolve("cpu"))?.Id);
        Assert.Equal("vulkan:0", Assert.Single(inventory.Resolve("0"))?.Id);
    }

    [Fact]
    public void Cpu_FallsBackToTheFirstNonGpuDeviceWithoutACpuProvider()
    {
        using var inventory = Inventory(
            new ListedProvider("vulkan", [Device("vulkan", 0, "llvmpipe (LLVM 22.1.8, 256 bits)", DeviceKind.Cpu)]));

        Assert.Equal("vulkan:0", inventory.Cpu?.Id);
    }

    [Fact]
    public void Cpu_IsNullWithoutANonGpuDevice()
    {
        using var inventory = Inventory(new ListedProvider("vulkan", [Device("vulkan", 0, "GPU", DeviceKind.DiscreteGpu)]));

        Assert.Null(inventory.Cpu);
        Assert.Throws<InvalidOperationException>(() => inventory.Resolve("cpu"));
    }

    [Fact]
    public void AutoPlacement_WithoutGpusTargetsTheCpuProviderNotASoftwareVulkanDevice()
    {
        var catalog = new ExecutionProviderCatalog(
        [
            new ListedProvider("vulkan", [Device("vulkan", 0, "llvmpipe (LLVM 22.1.8, 256 bits)", DeviceKind.Cpu)]),
            new ListedProvider("cpu", [Device("cpu", 0, "AMD Ryzen 9 7950X", DeviceKind.Cpu)]),
        ]);
        var services = new Microsoft.Extensions.DependencyInjection.ServiceCollection();
        services.AddSingleton(catalog);
        services.AddSharplightHosting(_ => { });
        using var provider = services.BuildServiceProvider();
        var manager = provider.GetRequiredService<IModelHostManager>();

        var report = manager.PlanFit(new ModelFootprint(1, 1, 1), new() { Device = "auto" });

        Assert.Equal("cpu:0", Assert.Single(report.Devices).Device.Id);
    }

    [Fact]
    public void Gpu_PrefersADiscreteGpuListedAfterAnIntegratedOne_WhileIndicesKeepTheProvidersOrder()
    {
        using var inventory = Inventory(
            new ListedProvider("vulkan",
            [
                Device("vulkan", 0, "AMD RADV RAPHAEL_MENDOCINO", DeviceKind.IntegratedGpu),
                Device("vulkan", 1, "NVIDIA RTX PRO 6000", DeviceKind.DiscreteGpu),
                Device("vulkan", 2, "llvmpipe", DeviceKind.Cpu),
            ]),
            new ListedProvider("cuda", [Device("cuda", 0, "NVIDIA RTX PRO 6000", DeviceKind.DiscreteGpu)]),
            new ListedProvider("cpu", [Device("cpu", 0, "AMD Ryzen 9 9950X", DeviceKind.Cpu)]));

        Assert.Equal("vulkan:1", Assert.Single(inventory.Resolve("gpu"))?.Id);
        Assert.Equal("vulkan:1", Assert.Single(inventory.Resolve("Vulkan"))?.Id);
        Assert.Equal("cuda:0", Assert.Single(inventory.Resolve("cuda"))?.Id);
        Assert.Equal("cpu:0", Assert.Single(inventory.Resolve("cpu"))?.Id);
        Assert.Equal(["vulkan:0", "vulkan:1"], inventory.Resolve("0,1").Select(device => device?.Id));
        Assert.Equal("vulkan:0", Assert.Single(inventory.Resolve("vulkan:0"))?.Id);
    }

    [Fact]
    public void Gpu_TakesTheIntegratedGpuWhenItIsTheOnlyOne_AndFailsWithoutAGpu()
    {
        using var integrated = Inventory(new ListedProvider("vulkan", [Device("vulkan", 0, "iGPU", DeviceKind.IntegratedGpu)]));
        using var none = Inventory(new ListedProvider("cpu", [Device("cpu", 0, "CPU", DeviceKind.Cpu)]));

        Assert.Equal("vulkan:0", Assert.Single(integrated.Resolve("gpu"))?.Id);
        Assert.Throws<InvalidOperationException>(() => none.Resolve("gpu"));
    }

    [Fact]
    public void OpenedDevicesKeepTheirCachesInTheRegisteredStorageLayout()
    {
        var layout = StorageLayout.Create(StorageMode.Custom, Path.Combine(Path.GetTempPath(), "sharplight-inventory"), StorageEnvironment.Process);
        var listed = new ListedProvider("cpu", [Device("cpu", 0, "CPU", DeviceKind.Cpu)]);
        var services = new ServiceCollection();
        services.AddSingleton(new ExecutionProviderCatalog([listed]));
        services.AddSharplightStorage(layout);
        services.AddSharplightHosting();
        using var provider = services.BuildServiceProvider();
        var inventory = provider.GetRequiredService<DeviceInventory>();

        Assert.Equal("cpu:0", inventory.ChooseAuto().Id);
        Assert.Throws<NotSupportedException>(() => inventory.Open(inventory.Cpu!));
        Assert.Same(layout, listed.OpenOptions?.Storage);
    }

    private static DeviceInventory Inventory(params IExecutionProvider[] providers) =>
        new(new ExecutionProviderCatalog(providers), Options.Create(new SharplightHostingOptions()));

    private static DeviceInfo Device(string provider, int index, string name, DeviceKind kind) =>
        new() { Provider = provider, Index = index, Name = name, Kind = kind };
}
