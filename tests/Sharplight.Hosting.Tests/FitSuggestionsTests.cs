using Sharplight.Hosting.Fit;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary><see cref="FitSuggestions"/> finds the changes that make a model fit, from a provider-neutral estimator and device list.</summary>
public sealed class FitSuggestionsTests
{
    private const long GiB = 1L << 30;

    private static readonly DeviceMemory s_gpu = new("gpu:0", "GPU A", true, 16 * GiB, 16 * GiB, true);
    private static readonly DeviceMemory s_gpu2 = new("gpu:1", "GPU B", true, 8 * GiB, 8 * GiB, true);
    private static readonly DeviceMemory s_system = new("cpu:0", "CPU", false, 32 * GiB, 32 * GiB, true);
    private static readonly IReadOnlyList<DeviceMemory> s_memory = [s_gpu, s_gpu2, s_system];

    private static readonly FitDevice[] s_devices =
    [
        new("gpu:0", true),
        new("gpu:1", true),
        new("gpu:all", true, IsSplit: true, SplitIds: ["gpu:0", "gpu:1"]),
        new("cpu:0", false),
    ];

    private static FitSuggestions Fit(params FitDevice[] devices) => new(devices.Length > 0 ? devices : s_devices, reserveBytes: GiB);

    /// <summary>Weights plus 256 KiB of f16 KV cache per token and slot (scaled by the cache type), half a GiB of activations.</summary>
    private static Func<FitConfiguration, CancellationToken, Task<ModelFootprint>> Estimator(long weights, string? failing = null) => (settings, _) =>
    {
        if (settings.KvCacheType == failing)
        {
            throw new InvalidOperationException("no estimate");
        }

        double scale = settings.KvCacheType switch { "f32" => 2, "q8_0" => 0.5, "q4_0" => 0.25, _ => 1 };
        long state = (long)(settings.ContextLength * (long)settings.Slots * (256L << 10) * scale);
        return Task.FromResult(new ModelFootprint(weights, state, GiB / 2));
    };

    private static async Task<(FitSuggestions Fit, FitReport Report)> PlanAsync(FitConfiguration settings, long weights)
    {
        var fit = Fit();
        var footprint = await Estimator(weights)(settings, CancellationToken.None);
        return (fit, fit.Plan(footprint, settings, s_memory));
    }

    [Fact]
    public async Task NothingIsSuggestedWhenTheModelFits()
    {
        var settings = new FitConfiguration("gpu:0", 8192);
        var (fit, report) = await PlanAsync(settings, 4 * GiB);
        Assert.True(report.FitsOnDevice);
        Assert.Empty(await fit.SuggestAsync(settings, report, s_memory, Estimator(4 * GiB), CancellationToken.None));
    }

    [Fact]
    public async Task SuggestsOffloadTheSmallestShorterContextASmallerCacheAndTheSplit()
    {
        // 8 GiB of weights + 8 GiB of cache at 32k: more than the 15 GiB GPU A has with the reserve.
        var settings = new FitConfiguration("gpu:0", 32768);
        var (fit, report) = await PlanAsync(settings, 8 * GiB);
        Assert.Equal(FitVerdict.NeedsOffload, report.Verdict);

        var changes = await fit.SuggestAsync(settings, report, s_memory, Estimator(8 * GiB), CancellationToken.None);
        Assert.Equal([FitChangeKind.CpuOffload, FitChangeKind.ShorterContext, FitChangeKind.SmallerKvCache, FitChangeKind.Split],
            changes.Select(change => change.Kind));
        Assert.True(changes[0].Settings.CpuOffload);
        Assert.Same(report, changes[0].Report);
        Assert.Equal(16384, changes[1].Settings.ContextLength);
        Assert.True(changes[1].Report!.FitsOnDevice);
        Assert.Equal("q8_0", changes[2].Settings.KvCacheType);
        Assert.Equal(12 * GiB + GiB / 2, changes[2].Footprint.Total);
        Assert.Equal("gpu:all", changes[3].Settings.DeviceId);
        Assert.True(changes[3].Verdict < report.Verdict);
    }

    [Fact]
    public async Task ShowsNoShorterContextWhenTheCallerSizesContexts()
    {
        var settings = new FitConfiguration("gpu:0", 32768);
        var (fit, report) = await PlanAsync(settings, 8 * GiB);
        var changes = await fit.SuggestAsync(settings, report, s_memory, Estimator(8 * GiB), CancellationToken.None, shorterContext: false);
        Assert.DoesNotContain(changes, change => change.Kind == FitChangeKind.ShorterContext);
    }

    [Fact]
    public async Task OneSlotIsSuggestedForSeveralSlots()
    {
        var settings = new FitConfiguration("gpu:0", 8192, Slots: 4);
        var (fit, report) = await PlanAsync(settings, 8 * GiB);
        var changes = await fit.SuggestAsync(settings, report, s_memory, Estimator(8 * GiB), CancellationToken.None);
        var slots = Assert.Single(changes, change => change.Kind == FitChangeKind.FewerSlots);
        Assert.Equal(1, slots.Settings.Slots);
        Assert.True(slots.Report!.FitsOnDevice);
    }

    [Fact]
    public async Task AFailedEstimateSkipsOnlyThatCandidate()
    {
        var settings = new FitConfiguration("gpu:0", 32768);
        var (fit, report) = await PlanAsync(settings, 8 * GiB);
        var changes = await fit.SuggestAsync(settings, report, s_memory, Estimator(8 * GiB, failing: "q8_0"), CancellationToken.None);
        Assert.Equal("q4_0", Assert.Single(changes, change => change.Kind == FitChangeKind.SmallerKvCache).Settings.KvCacheType);
    }

    [Fact]
    public async Task AMixtureOfExpertsModelLargerThanMemoryIsOfferedExpertsOnDisk()
    {
        var settings = new FitConfiguration("gpu:0", 4096, CpuOffload: true);
        var (fit, report) = await PlanAsync(settings, 80 * GiB);
        Assert.Equal(FitVerdict.DoesNotFit, report.Verdict);

        var changes = await fit.SuggestAsync(settings, report, s_memory, Estimator(80 * GiB), CancellationToken.None, expertBytes: 70 * GiB);
        var disk = Assert.Single(changes, change => change.Kind == FitChangeKind.ExpertsOnDisk);
        Assert.True(disk.Settings is { CpuOffload: true, ExpertsOnDisk: true });
        Assert.True(disk.Report!.ExpertsFromDisk);
        Assert.True(FitAdvice.DiskBytes(disk.Report) > 0);

        var dense = await fit.SuggestAsync(settings, report, s_memory, Estimator(80 * GiB), CancellationToken.None);
        Assert.DoesNotContain(dense, change => change.Kind == FitChangeKind.ExpertsOnDisk);
    }

    [Fact]
    public async Task SizesTheLongestContextsAndTheSizingRows()
    {
        var settings = new FitConfiguration("gpu:0", 8192);
        var fit = Fit();
        var contexts = await fit.SizeContextAsync(settings, s_memory, 131072, 0, Estimator(8 * GiB), CancellationToken.None);
        // 15 GiB - 8.5 GiB leaves room for at most 26,624 tokens of cache on GPU A.
        Assert.InRange(contexts.OnDevice!.Value, 16384, 26624);
        Assert.True(contexts.WithOffload > contexts.OnDevice);
        Assert.False(contexts.ExpertOffload);

        var report = fit.Plan(await Estimator(8 * GiB)(settings, CancellationToken.None), settings, s_memory);
        var rows = await fit.SizingAsync(settings, report, contexts, s_memory, Estimator(8 * GiB), CancellationToken.None);
        Assert.Equal([FitChangeKind.LongestContextOnDevice, FitChangeKind.LongestContextWithOffload, FitChangeKind.OtherKvCache],
            rows.Select(row => row.Kind));
        Assert.Equal(contexts.OnDevice, rows[0].Settings.ContextLength);
        Assert.False(rows[0].Settings.CpuOffload);
        Assert.Equal(FitVerdict.NeedsOffload, rows[1].Verdict);
        Assert.True(rows[1].Settings.CpuOffload);
        Assert.Equal("q8_0", rows[2].Settings.KvCacheType);
        Assert.Equal(report.Footprint.Total - GiB, rows[2].Footprint.Total);
    }

    [Fact]
    public void GpuBytesAddsUpTheSplitElseTakesTheLargestDiscreteGpu()
    {
        Assert.Equal(24 * GiB, Fit().GpuBytes(s_memory));

        var igpu = new DeviceMemory("gpu:2", "iGPU", true, 24 * GiB, 24 * GiB, true);
        var fit = Fit(new FitDevice("gpu:0", true), new FitDevice("gpu:2", true, IsUnified: true), new FitDevice("cpu:0", false));
        Assert.Equal(16 * GiB, fit.GpuBytes([s_gpu, igpu, s_system]));
    }

    [Fact]
    public void PlanDownloadTakesTheSplitWhenItFitsBetter()
    {
        var fit = Fit();
        var footprint = new ModelFootprint(18 * GiB, GiB / 2, GiB / 2);
        var (report, split) = fit.PlanDownload(footprint, new FitConfiguration(null, 4096, CpuOffload: true), s_memory);
        Assert.True(split);
        Assert.Equal(2, report.Devices.Count);

        var (small, smallSplit) = fit.PlanDownload(new ModelFootprint(4 * GiB, GiB / 2, GiB / 2), new FitConfiguration(null, 4096, CpuOffload: true), s_memory);
        Assert.False(smallSplit);
        Assert.Equal(FitVerdict.Fits, small.Verdict);
    }

    [Fact]
    public void QueryResolvesSplitMembersAndTheSystemMemory()
    {
        var query = Fit().Query(new ModelFootprint(GiB, 0, 0), new FitConfiguration("gpu:all", 4096, CpuOffload: true), s_memory);
        Assert.Equal(["gpu:0", "gpu:1"], query.Targets.Select(target => target.Id));
        Assert.Same(s_system, query.SystemMemory);
        Assert.True(query.CpuOffload);
        Assert.Equal(GiB, query.ReserveBytes);

        var cpu = Fit().Query(new ModelFootprint(GiB, 0, 0), new FitConfiguration("cpu:0", 4096, CpuOffload: true), s_memory);
        Assert.False(cpu.CpuOffload);
        Assert.Equal("cpu:0", Assert.Single(cpu.Targets).Id);
    }
}
