using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Metal;
using Sharplight.Runtime;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>Devices the family tests run on.</summary>
internal static class TestDevices
{
    /// <summary>
    /// The CPU, or the test GPU (Vulkan, CUDA with <c>SHARPLIGHT_TEST_PROVIDER=cuda</c> or Metal with <c>SHARPLIGHT_TEST_PROVIDER=metal</c>;
    /// skips without one).
    /// </summary>
    internal static IComputeDevice OpenDevice(bool gpu)
    {
        if (!gpu)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        IExecutionProvider p = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() switch
        {
            CudaProvider.ProviderName => new CudaProvider(),
            MetalProvider.ProviderName => new MetalProvider(),
            _ => new VulkanProvider(),
        };
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, $"{p.Name} is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, $"no {p.Name} device");
        return p.OpenDevice(dev!);
    }
}
