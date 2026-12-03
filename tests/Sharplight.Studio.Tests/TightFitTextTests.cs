using Sharplight.Hosting.Fit;
using Sharplight.Runtime;
using Sharplight.Studio.ViewModels.Models;

namespace Sharplight.Studio.Tests;

/// <summary>A model that fits the GPU's stable budget but not the memory free at the moment shows as a tight fit, not as offload (#1263).</summary>
public sealed class TightFitTextTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void TightFit_IsAGoodVerdictWithAWarning()
    {
        // A 16 GB Mac: an 11 GiB working set, 3 GiB free right now.
        var gpu = new DeviceMemory("metal:0", "Apple M1 Pro", true, 11 * GiB, 3 * GiB, true) { StableFreeBytes = 11 * GiB };
        var report = FitPlanner.Plan(new FitQuery { Footprint = new ModelFootprint(13 * GiB / 2, GiB, GiB / 2), Targets = [gpu], ReserveBytes = GiB });

        Assert.Equal(FitVerdict.Fits, report.Verdict);
        Assert.True(report.IsTight);
        Assert.True(FitText.IsGood(report));
        Assert.Equal("Fits on the GPU (tight)", FitText.Title(report));
        Assert.Contains("Tight: only 2", FitText.Message(report, FitText.Target(report)), StringComparison.Ordinal);
    }

    [Fact]
    public void RoomyFit_HasNoWarning()
    {
        var gpu = new DeviceMemory("metal:0", "Apple M1 Pro", true, 11 * GiB, 10 * GiB, true) { StableFreeBytes = 11 * GiB };
        var report = FitPlanner.Plan(new FitQuery { Footprint = new ModelFootprint(6 * GiB, GiB, GiB / 2), Targets = [gpu], ReserveBytes = GiB });

        Assert.False(report.IsTight);
        Assert.Equal("Fits on the GPU", FitText.Title(report));
        Assert.DoesNotContain("Tight", FitText.Message(report, FitText.Target(report)), StringComparison.Ordinal);
    }
}
