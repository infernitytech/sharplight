using Sharplight.Runtime;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu.Tests;

/// <summary>The subgroup width the kernels are compiled for, per adapter (#2131): native, logical, or none.</summary>
public sealed class WebGpuAdapterSummaryTests
{
    private static WebGpuAdapterSummary Summary(bool subgroups, uint min, uint max, uint reportedMin = 0, uint reportedMax = 0, int? requested = null) => new(
        new WebGpuAdapterInfo("test", "", "Test GPU", "", WgpuBackendType.Vulkan, WgpuAdapterType.DiscreteGPU, 0, 0, reportedMin, reportedMax),
        default, Float16: false, subgroups, min, max, requested);

    [Fact]
    public void AFixedSizeGivesNativeSubgroups()
    {
        var summary = Summary(true, 32, 32);
        Assert.Null(summary.Unsupported);
        Assert.Equal(32, summary.KernelSubgroupSize);
        Assert.False(summary.LogicalSubgroups);
        Assert.Contains(DeviceFeatures.SubgroupOps, summary.Features());
    }

    [Fact]
    public void AVaryingSizeGivesLogicalSubgroupsOfTheSmallest()
    {
        var measured = Summary(true, 32, 64);
        Assert.Null(measured.Unsupported);
        Assert.Equal(32, measured.KernelSubgroupSize);
        Assert.True(measured.LogicalSubgroups);

        // A browser reports a range; the probe's shader may have got one size only.
        var reported = Summary(true, 32, 32, reportedMin: 16, reportedMax: 64);
        Assert.Equal(16, reported.KernelSubgroupSize);
        Assert.True(reported.LogicalSubgroups);
        Assert.Equal("16", reported.ToDeviceInfo(0, 1L << 30).Capabilities["subgroup_size"]);
    }

    [Fact]
    public void NoSubgroupsCompileForOneLane()
    {
        var summary = Summary(false, 0, 0);
        Assert.Null(summary.Unsupported);
        Assert.Equal(1, summary.KernelSubgroupSize);
        Assert.False(summary.LogicalSubgroups);
        Assert.DoesNotContain(DeviceFeatures.SubgroupOps, summary.Features());
    }

    [Fact]
    public void ARequestedSizeMustFitTheHardware()
    {
        Assert.True(Summary(true, 32, 32, requested: 8) is { Unsupported: null, KernelSubgroupSize: 8, LogicalSubgroups: true });
        Assert.True(Summary(true, 32, 32, requested: 1) is { Unsupported: null, KernelSubgroupSize: 1, LogicalSubgroups: false });
        Assert.True(Summary(true, 32, 32, requested: 32) is { Unsupported: null, LogicalSubgroups: false });
        Assert.NotNull(Summary(true, 32, 32, requested: 64).Unsupported);
        Assert.NotNull(Summary(true, 32, 32, requested: 12).Unsupported);
        Assert.NotNull(Summary(false, 0, 0, requested: 8).Unsupported);
    }

    [Fact]
    public void PackedIntDotIsAFeatureOfGpusBehindVulkanOrD3D12Only()
    {
        static WebGpuAdapterSummary Of(WgpuBackendType backend, WgpuAdapterType type, bool packed = true, bool subgroups = true) => new(
            new WebGpuAdapterInfo("test", "", "Test GPU", "", backend, type, 0, 0, 0, 0), default, Float16: false, subgroups, 32, 32)
        {
            PackedIntDot = packed,
        };

        Assert.Contains(DeviceFeatures.IntDot, Of(WgpuBackendType.Vulkan, WgpuAdapterType.DiscreteGPU).Features());
        Assert.Contains(DeviceFeatures.IntDot, Of(WgpuBackendType.D3D12, WgpuAdapterType.IntegratedGPU).Features());
        // Apple's GPUs have no packed int8 dot product; lavapipe (the test adapter) is a CPU; the int-dot matvec needs subgroups.
        Assert.DoesNotContain(DeviceFeatures.IntDot, Of(WgpuBackendType.Metal, WgpuAdapterType.IntegratedGPU).Features());
        Assert.DoesNotContain(DeviceFeatures.IntDot, Of(WgpuBackendType.Vulkan, WgpuAdapterType.CPU).Features());
        Assert.DoesNotContain(DeviceFeatures.IntDot, Of(WgpuBackendType.Vulkan, WgpuAdapterType.DiscreteGPU, subgroups: false).Features());
        Assert.DoesNotContain(DeviceFeatures.IntDot, Of(WgpuBackendType.Vulkan, WgpuAdapterType.DiscreteGPU, packed: false).Features());
    }
}
