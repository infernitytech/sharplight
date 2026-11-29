using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Hosting.Tests;

/// <summary>The device the CLI and the samples open, and <see cref="DevicePool"/>'s by name: discrete GPUs first unless an index is given (#407).</summary>
public sealed class SampleRuntimeDeviceTests
{
    private static readonly ListedProvider s_vulkan = new("vulkan",
        [Device(0, DeviceKind.IntegratedGpu), Device(1, DeviceKind.DiscreteGpu), Device(2, DeviceKind.Cpu), Device(3, DeviceKind.DiscreteGpu)],
        info => new FakeMemoryDevice(info, default));

    [Fact]
    public void WithoutAnIndex_ADiscreteGpuIsTaken_AndItsIndexIsTheProviders()
    {
        Assert.Equal(1, SampleRuntime.GetDevice(s_vulkan, null).Index);
        Assert.Equal([1, 3], SampleRuntime.GetDevices(s_vulkan, null, 2).Select(device => device.Index));
        Assert.Equal([1, 3, 0, 2], DevicePreference.Order(s_vulkan.GetDevices()).Select(device => device.Index));
    }

    [Fact]
    public void AnIndex_IsThePositionInTheProvidersList()
    {
        Assert.Equal(0, SampleRuntime.GetDevice(s_vulkan, 0).Index);
        Assert.Equal([0, 1], SampleRuntime.GetDevices(s_vulkan, 0, 2).Select(device => device.Index));
        Assert.Throws<SampleException>(() => SampleRuntime.GetDevice(s_vulkan, 4));
        Assert.Throws<SampleException>(() => SampleRuntime.GetDevices(s_vulkan, null, 5));
        Assert.Throws<SampleException>(() => SampleRuntime.GetDevice(new ListedProvider("vulkan", []), null));
    }

    [Fact]
    public void ADevicePool_OpensThePreferredDeviceOfAProvider()
    {
        using var pool = new DevicePool();
        var catalog = new ExecutionProviderCatalog([s_vulkan]);

        Assert.Equal(1, pool.Open(catalog, "vulkan").Info.Index);
        Assert.Equal(0, pool.Open(catalog, "vulkan", 0).Info.Index);
        Assert.Throws<ArgumentOutOfRangeException>(() => pool.Open(catalog, "vulkan", 4));
    }

    private static DeviceInfo Device(int index, DeviceKind kind) => new() { Provider = "vulkan", Index = index, Name = $"GPU {index}", Kind = kind };
}
