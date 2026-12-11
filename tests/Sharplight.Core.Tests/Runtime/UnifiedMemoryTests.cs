using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>
/// #2869: integrated GPUs count the host's MemAvailable (page cache included) as <see cref="DeviceMemoryInfo.StableAvailable"/>; discrete ones
/// keep the driver's figures; the opt-out reports the host figure without counting it.
/// </summary>
public sealed class UnifiedMemoryTests
{
    private const long GiB = 1L << 30;

    /// <summary>A GB10 after 78 GiB of model files were read: the driver's free memory follows MemFree.</summary>
    private static readonly DeviceMemoryInfo Driver = new(121 * GiB, 121 * GiB, 78 * GiB, 0, true);

    [Fact]
    public void MemInfoFieldsParseInBytes()
    {
        string[] meminfo =
        [
            "MemTotal:       127535680 kB",
            "MemFree:        44985344 kB",
            "MemAvailable:   124335104 kB",
            "Cached:         80737280 kB",
            "SwapFree:              0 kB",
        ];
        Assert.Equal(124335104L * 1024, HostMemory.MemInfoField(meminfo, "MemAvailable"));
        Assert.Equal(44985344L * 1024, HostMemory.MemInfoField(meminfo, "MemFree"));
        Assert.Equal(0, HostMemory.MemInfoField(meminfo, "SwapFree"));
        // A prefix of another field is no match.
        Assert.Null(HostMemory.MemInfoField(meminfo, "Mem"));
        Assert.Null(HostMemory.MemInfoField(meminfo, "HugePages_Free"));
        Assert.Null(HostMemory.MemInfoField(["MemAvailable: n/a"], "MemAvailable"));
    }

    [Fact]
    public void AnIntegratedDeviceCountsMemAvailableWithinItsRoom()
    {
        var info = UnifiedMemory.Apply(Driver, room: 121 * GiB, reusable: 0, hostAvailable: 118 * GiB, enabled: true);
        Assert.Equal(43 * GiB, info.Available);
        Assert.Equal(118 * GiB, info.StableAvailable);
        Assert.Equal(118 * GiB, info.PlanningAvailable);
        Assert.Equal(118 * GiB, info.HostAvailable);

        // A budget or memory cap bounds it.
        Assert.Equal(64 * GiB, UnifiedMemory.Apply(Driver, 64 * GiB, 0, 118 * GiB, true).PlanningAvailable);
        // Never below the driver's figure.
        Assert.Equal(43 * GiB, UnifiedMemory.Apply(Driver, 121 * GiB, 0, 10 * GiB, true).PlanningAvailable);
    }

    [Fact]
    public void ADiscreteDeviceOrAnUnknownHostFigureLeavesTheDriverFigures()
    {
        var info = UnifiedMemory.Apply(Driver, 121 * GiB, 0, hostAvailable: null, enabled: true);
        Assert.Equal(Driver, info);
        Assert.Null(info.StableAvailable);
        Assert.Equal(43 * GiB, info.PlanningAvailable);
        Assert.Equal("", UnifiedMemory.RefusalNote("cuda:0", info, 48 * GiB));
    }

    [Fact]
    public void TheOptOutReportsTheHostFigureWithoutCountingIt()
    {
        var info = UnifiedMemory.Apply(Driver, 121 * GiB, 0, 118 * GiB, enabled: false);
        Assert.Null(info.StableAvailable);
        Assert.Equal(43 * GiB, info.PlanningAvailable);
        Assert.Equal(118 * GiB, info.HostAvailable);

        string note = UnifiedMemory.RefusalNote("NVIDIA GB10", info, 49 * GiB);
        Assert.Contains("the driver reports 44032 MiB free", note, StringComparison.Ordinal);
        Assert.Contains("MemAvailable is 120832 MiB", note, StringComparison.Ordinal);
        Assert.Contains("page cache", note, StringComparison.Ordinal);
        Assert.Contains(UnifiedMemory.Toggle, note, StringComparison.Ordinal);

        // Too little even with the page cache: both figures, no page cache hint.
        Assert.DoesNotContain("page cache", UnifiedMemory.RefusalNote("NVIDIA GB10", info, 200 * GiB), StringComparison.Ordinal);
    }

    [Fact]
    public void TheDescriptionNamesThePlanningAndHostFigures()
    {
        string text = UnifiedMemory.Apply(Driver, 121 * GiB, 0, 118 * GiB, true).ToString();
        Assert.Contains("available 44032 MiB", text, StringComparison.Ordinal);
        Assert.Contains("planning available 120832 MiB", text, StringComparison.Ordinal);
        Assert.Contains("host MemAvailable 120832 MiB", text, StringComparison.Ordinal);
    }
}
