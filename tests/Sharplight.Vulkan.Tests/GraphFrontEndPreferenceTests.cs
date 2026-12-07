using Sharplight.Runtime;
using Vortice.Vulkan;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Vulkan's <see cref="DeviceInfo.PrefersGraphFrontEnds"/> (#1546, moved out of Core in #2049): discrete GPUs run graph front ends faster
/// than the host, integrated / virtual GPUs and CPU implementations (llvmpipe) do not. No device needed.
/// </summary>
public sealed class GraphFrontEndPreferenceTests
{
    [Theory]
    [InlineData(VkPhysicalDeviceType.DiscreteGpu, true)]
    [InlineData(VkPhysicalDeviceType.IntegratedGpu, false)]
    [InlineData(VkPhysicalDeviceType.VirtualGpu, false)]
    [InlineData(VkPhysicalDeviceType.Cpu, false)]
    [InlineData(VkPhysicalDeviceType.Other, false)]
    public void OnlyDiscreteGpusPreferGraphFrontEnds(VkPhysicalDeviceType type, bool prefers)
        => Assert.Equal(prefers, PhysicalDeviceInfo.PrefersGraphFrontEndsOf(type));

    [Theory]
    [InlineData(DeviceKind.DiscreteGpu, true)]
    [InlineData(DeviceKind.IntegratedGpu, false)]
    public void ProfileDevicesFollowTheProfilesKind(DeviceKind kind, bool prefers)
    {
        var profile = new DeviceProfile
        {
            Provider = VulkanProvider.ProviderName,
            Name = "test",
            Kind = kind,
            CodeTarget = SpirvCodeGenerator.CodeTarget,
            SubgroupSize = 32,
            MaxSharedMemory = 49152,
        };
        Assert.Equal(prefers, new VulkanProfileDevice(profile, new DeviceOptions()).Info.PrefersGraphFrontEnds);
    }
}
