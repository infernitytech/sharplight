using Microsoft.Extensions.DependencyInjection;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Settings;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The experimental WebGPU provider in Studio (#2185): registered only with the opt-in setting, its adapters (no UUID) paired with the
/// Vulkan device of the same GPU, and a per-GPU provider choice.
/// </summary>
public sealed class WebGpuProviderSettingTests
{
    private static DeviceInfo Adapter(string name = "NVIDIA RTX Test", int index = 0, string backend = "Vulkan") => new()
    {
        Provider = "webgpu",
        Index = index,
        Name = name,
        Kind = DeviceKind.DiscreteGpu,
        TotalMemory = 24L << 30,
        Vendor = "nvidia",
        Capabilities = new Dictionary<string, string> { ["webgpu_backend"] = backend },
    };

    private static DeviceDiscovery Discover(params DeviceInfo[] adapters)
    {
        var vulkan = new FakeGpuProvider("vulkan",
        [
            FakeGpuProvider.Gpu("vulkan", ProviderFixtures.VulkanUuid),
            FakeGpuProvider.Gpu("vulkan", "FEDCBA9876543210FEDCBA9876543210", index: 1),
        ]);
        var cuda = new FakeGpuProvider("cuda", [FakeGpuProvider.Gpu("cuda", ProviderFixtures.CudaUuid, cudaDriver: "13.2")]);
        var webGpu = new FakeGpuProvider("webgpu", adapters);
        var cpu = new FakeGpuProvider("cpu", [new DeviceInfo { Provider = "cpu", Index = 0, Name = "CPU", Kind = DeviceKind.Cpu }]);
        return DeviceCatalog.Discover(new ExecutionProviderCatalog([vulkan, cuda, webGpu, cpu]));
    }

    [Fact]
    public void WebGpuAdapters_JoinTheVulkanDeviceOfTheirGpu_InOrder()
    {
        var selector = new DeviceProviderSelector(Discover(Adapter(index: 0), Adapter(index: 1)));

        Assert.Equal(2, selector.Gpus.Count);
        Assert.Equal(["vulkan:0", "cuda:0", "webgpu:0"], selector.Gpus[0].Entries.Select(entry => entry.Id));
        Assert.Equal(["vulkan:1", "webgpu:1"], selector.Gpus[1].Entries.Select(entry => entry.Id));
        Assert.Equal("NVIDIA RTX Test (WebGPU) · 24.0 GB", selector.Gpus[1].Entries[1].Display);
        // Automatic stays on Vulkan.
        Assert.Equal("vulkan:0", selector.Devices[0].Id);
    }

    [Fact]
    public void AnAdapterWithoutAMatch_StaysAGpuOfItsOwn()
    {
        var selector = new DeviceProviderSelector(Discover(Adapter(name: "Other GPU")));

        Assert.Equal(3, selector.Gpus.Count);
        Assert.Equal(["webgpu:0"], selector.Gpus[2].Entries.Select(entry => entry.Id));
    }

    [Fact]
    public void PickingWebGpu_IsSavedPerGpu_AndTheDefaultDeviceFollows()
    {
        using var services = new TestServices();
        ProviderFixtures.Wire(services, Discover(Adapter(index: 0)));
        var page = new SettingsPageViewModel(services.Services);
        var row = page.GpuProviders[0];
        Assert.Equal([ProviderChoice.Automatic, ProviderChoice.Vulkan, ProviderChoice.Cuda, ProviderChoice.WebGpu], row.Choices.Select(item => item.Value));

        row.Selected = ProviderChoiceItem.WebGpu;

        Assert.Equal(ProviderChoice.WebGpu, Assert.Single(services.Settings.Current.DeviceProviders).Value);
        Assert.Equal("WebGPU", row.SelectionText);
        Assert.Equal("webgpu:0", services.Settings.Current.DefaultLoad.DeviceId);
    }

    [Fact]
    public void TheSetting_IsSaved()
    {
        using var services = new TestServices();
        var page = new SettingsPageViewModel(services.Services);
        Assert.False(page.WebGpuProvider);

        page.WebGpuProvider = true;

        Assert.True(services.Settings.Current.WebGpuProvider);
    }

    [Fact]
    public void TheProvider_IsRegisteredOnlyWhenTheSettingIsOn()
    {
        static IEnumerable<string> Names(bool webGpu)
        {
            using var container = new ServiceCollection().AddStudioProviders(webGpu).BuildServiceProvider();
            return [.. container.GetServices<IExecutionProvider>().Select(provider => provider.Name)];
        }

        Assert.DoesNotContain("webgpu", Names(webGpu: false));
        Assert.Equal(StudioProviderExtensions.ShipsWebGpu, Names(webGpu: true).Contains("webgpu"));
    }
}
