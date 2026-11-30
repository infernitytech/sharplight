using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary><see cref="DeviceInfo.ConcurrentWorkgroupsOf"/>: 256-thread workgroups per compute unit times units, 0 when unknown.</summary>
public sealed class ConcurrentWorkgroupsTests
{
    [Theory]
    [InlineData(82, 1536, 492)]     // RTX PRO 4500 Blackwell (sm_120)
    [InlineData(128, 1536, 768)]    // RTX 4090 (sm_89)
    [InlineData(108, 2048, 864)]    // A100 (sm_80)
    [InlineData(12, 2048, 96)]      // a 12-CU RDNA iGPU: 2 SIMDs x 16 waves x 64 lanes
    [InlineData(4, 128, 4)]         // fewer threads than one workgroup per unit: one each
    [InlineData(0, 1536, 0)]
    [InlineData(82, 0, 0)]
    public void FromComputeUnits(long units, long threads, int expected)
        => Assert.Equal(expected, DeviceInfo.ConcurrentWorkgroupsOf(units, threads));
}
