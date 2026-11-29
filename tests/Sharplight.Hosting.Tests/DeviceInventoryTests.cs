using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Sharplight.Runtime;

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

        var report = manager.PlanFit(new ModelFootprint(1, 1, 1), "auto");

        Assert.Equal("cpu:0", Assert.Single(report.Devices).Device.Id);
    }

    private static DeviceInventory Inventory(params IExecutionProvider[] providers) =>
        new(new ExecutionProviderCatalog(providers), Options.Create(new ModelHostingOptions()));

    private static DeviceInfo Device(string provider, int index, string name, DeviceKind kind) =>
        new() { Provider = provider, Index = index, Name = name, Kind = kind };

    /// <summary>An available provider that only lists devices.</summary>
    private sealed class ListedProvider(string name, IReadOnlyList<DeviceInfo> devices) : IExecutionProvider
    {
        public string Name => name;

        public string? PortableCodeFormat => null;

        public ProviderAvailability CheckAvailability() => ProviderAvailability.Available();

        public IReadOnlyList<DeviceInfo> GetDevices() => devices;

        public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null) => throw new NotSupportedException();

        public bool CanCompileFor(DeviceProfile profile) => false;

        public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public void Dispose()
        {
        }
    }
}
