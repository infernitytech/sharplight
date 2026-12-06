using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>The canonical <see cref="DeviceInfo.Uuid"/> format and the physical-device key built from it (#1754).</summary>
public sealed class DevicePhysicalIdTests
{
    [Theory]
    [InlineData("01234567-89ab-cdef-0123-456789abcdef", "0123456789ABCDEF0123456789ABCDEF")]
    [InlineData("0123456789ABCDEF0123456789ABCDEF", "0123456789ABCDEF0123456789ABCDEF")]
    [InlineData("GPU-01234567-89ab-cdef-0123-456789abcdef", "0123456789ABCDEF0123456789ABCDEF")]
    [InlineData(" {01234567-89AB-CDEF-0123-456789ABCDEF} ", "0123456789ABCDEF0123456789ABCDEF")]
    [InlineData("00000001000002a4", "00000001000002A4")]
    [InlineData("worker-7f3a", "worker-7f3a")]
    [InlineData("", null)]
    [InlineData("  ", null)]
    [InlineData(null, null)]
    public void NormalizeUuid_BringsSpellingsToUppercaseHex(string? uuid, string? expected)
    {
        Assert.Equal(expected, DeviceInfo.NormalizeUuid(uuid));
    }

    [Fact]
    public void TheSameGpuThroughCudaAndVulkan_IsOnePhysicalDevice()
    {
        var cuda = Gpu("cuda", 0, new Guid("01234567-89ab-cdef-0123-456789abcdef").ToString());
        var vulkan = Gpu("vulkan", 0, "0123456789ABCDEF0123456789ABCDEF");
        var other = Gpu("vulkan", 1, "FEDCBA9876543210FEDCBA9876543210");

        Assert.True(cuda.IsSamePhysicalDevice(vulkan));
        Assert.False(vulkan.IsSamePhysicalDevice(other));
        Assert.Equal("0123456789ABCDEF0123456789ABCDEF", cuda.PhysicalId);
    }

    [Fact]
    public void WithoutAUuid_TheKeyIsProviderAndIndex()
    {
        var a = Gpu("vulkan", 0, null);
        var b = Gpu("cuda", 0, null);

        Assert.Equal("vulkan:0", a.PhysicalId);
        Assert.False(a.IsSamePhysicalDevice(b));
        Assert.True(a.IsSamePhysicalDevice(a with { }));
    }

    [Theory]
    [InlineData("00000000000000000000000000000000")]
    [InlineData("00000000-0000-0000-0000-000000000000")]
    public void AnAllZeroUuid_IsNoIdentity(string uuid)
    {
        var a = Gpu("vulkan", 1, uuid);
        var b = Gpu("vulkan", 2, uuid);

        Assert.Equal("vulkan:1", a.PhysicalId);
        Assert.False(a.IsSamePhysicalDevice(b));
    }

    private static DeviceInfo Gpu(string provider, int index, string? uuid) =>
        new() { Provider = provider, Index = index, Name = "GPU", Kind = DeviceKind.DiscreteGpu, Uuid = uuid };
}
