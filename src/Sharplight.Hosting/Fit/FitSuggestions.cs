using Sharplight.Runtime;

namespace Sharplight.Hosting.Fit;

/// <summary>
/// Builds <see cref="FitQuery"/>s for a machine's devices, resident models and reserve, plans them with <see cref="FitPlanner"/>, and finds
/// changes that make a model fit: CPU offload, experts on disk, a shorter context, a smaller KV cache, fewer slots, a split over the GPUs
/// (<see cref="SuggestAsync"/>); and the longest contexts that fit (<see cref="SizeContextAsync"/>, <see cref="SizingAsync"/>).
/// </summary>
/// <remarks>
/// Provider-neutral: footprints come from the caller's estimator (for an engine model, <c>LlmModel.EstimateFootprint</c> or
/// <c>IModelHostManager.PlanFit</c> with the settings applied), devices from <see cref="FitDevice"/> and <see cref="DeviceMemory"/>. Wording is the caller's.
/// </remarks>
public sealed class FitSuggestions
{
    /// <summary>The shortest context <see cref="SuggestAsync"/> suggests.</summary>
    public const int MinSuggestedContext = 1024;

    /// <summary>The halvings of the context <see cref="SuggestAsync"/> tries.</summary>
    public const int ContextSteps = 5;

    private readonly IReadOnlyList<FitDevice> _devices;
    private readonly IReadOnlyList<ResidentUsage> _residents;

    /// <param name="devices">The devices a model can be loaded on; the first is the default (the one a null device id resolves to).</param>
    /// <param name="residents">The resident models.</param>
    /// <param name="reserveBytes">Memory kept free on every device.</param>
    public FitSuggestions(IReadOnlyList<FitDevice> devices, IReadOnlyList<ResidentUsage>? residents = null, long reserveBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(devices);
        _devices = devices;
        _residents = residents ?? [];
        ReserveBytes = Math.Max(0, reserveBytes);
    }

    /// <summary>The devices, the default first.</summary>
    public IReadOnlyList<FitDevice> Devices => _devices;

    /// <summary>Memory kept free on every device, in bytes.</summary>
    public long ReserveBytes { get; }

    /// <summary>The split choice, or null when there is none.</summary>
    public FitDevice? SplitDevice => _devices.FirstOrDefault(device => device.IsSplit);

    /// <summary>The device a load with <paramref name="deviceId"/> goes to (the default when it names none of <see cref="Devices"/>).</summary>
    /// <param name="deviceId">The device id of the settings.</param>
    public FitDevice? ResolveDevice(string? deviceId)
        => _devices.FirstOrDefault(device => device.Id == deviceId) ?? _devices.FirstOrDefault();

    /// <summary>The memory entries of the GPUs <paramref name="split"/> puts layers on (every GPU entry when it names none).</summary>
    /// <param name="split">A split device.</param>
    /// <param name="memory">The devices' memory.</param>
    public static IReadOnlyList<DeviceMemory> SplitMembers(FitDevice split, IReadOnlyList<DeviceMemory> memory)
    {
        ArgumentNullException.ThrowIfNull(split);
        ArgumentNullException.ThrowIfNull(memory);
        var gpus = memory.Where(entry => entry.IsGpu);
        return split.SplitIds is { } ids ? [.. gpus.Where(entry => ids.Contains(entry.Id, StringComparer.Ordinal))] : [.. gpus];
    }

    /// <summary>The query for loading a model of <paramref name="footprint"/> with <paramref name="settings"/>.</summary>
    /// <param name="footprint">The estimated footprint.</param>
    /// <param name="settings">The settings (device, CPU offload, experts on disk).</param>
    /// <param name="memory">The devices' memory.</param>
    public FitQuery Query(ModelFootprint footprint, FitConfiguration settings, IReadOnlyList<DeviceMemory> memory)
    {
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentNullException.ThrowIfNull(memory);
        var device = ResolveDevice(settings.DeviceId);
        IReadOnlyList<DeviceMemory> targets = device is null ? []
            : device.IsSplit ? SplitMembers(device, memory)
            : [.. memory.Where(entry => entry.Id == device.Id)];
        // Offloaded layers go to the CPU device (the first non-GPU one).
        var cpu = _devices.FirstOrDefault(option => !option.IsGpu);
        var system = memory.FirstOrDefault(entry => entry.Id == cpu?.Id) ?? memory.FirstOrDefault(entry => !entry.IsGpu);
        return new FitQuery
        {
            Footprint = footprint,
            Targets = targets,
            SystemMemory = system,
            ReserveBytes = ReserveBytes,
            Residents = _residents,
            CpuOffload = settings.CpuOffload && device?.IsGpu == true && system is not null,
            ExpertsOnDisk = settings.ExpertsOnDisk && settings.CpuOffload,
        };
    }

    /// <summary>Plans loading a model of <paramref name="footprint"/> with <paramref name="settings"/>.</summary>
    /// <param name="footprint">The estimated footprint.</param>
    /// <param name="settings">The settings.</param>
    /// <param name="memory">The devices' memory.</param>
    public FitReport Plan(ModelFootprint footprint, FitConfiguration settings, IReadOnlyList<DeviceMemory> memory)
        => FitPlanner.Plan(Query(footprint, settings, memory));

    /// <summary>
    /// The GPU memory a model could use (<see cref="DeviceMemory.UsableBytes"/>): the GPUs of the split choice added up when there is one,
    /// else the largest single GPU. With a discrete GPU present, integrated (unified-memory) GPUs do not count — their memory is system
    /// memory, which callers rate on its own.
    /// </summary>
    /// <param name="memory">The devices' memory.</param>
    public long GpuBytes(IReadOnlyList<DeviceMemory> memory)
    {
        ArgumentNullException.ThrowIfNull(memory);
        if (SplitDevice is { } split)
        {
            return SplitMembers(split, memory).Sum(entry => entry.UsableBytes);
        }

        var gpus = memory.Where(entry => entry.IsGpu).ToList();
        var unified = _devices.Where(option => option.IsGpu && option.IsUnified).Select(option => option.Id).ToHashSet(StringComparer.Ordinal);
        var discrete = gpus.Where(entry => !unified.Contains(entry.Id)).ToList();
        return (discrete.Count > 0 ? discrete : gpus).Select(entry => entry.UsableBytes).DefaultIfEmpty(0).Max();
    }

    /// <summary>
    /// Plans a model that is not loaded yet with <paramref name="settings"/> (callers usually turn CPU offload on, to tell how much would
    /// run on the CPU): on the settings' device, or split over the GPUs when that fits better.
    /// </summary>
    /// <param name="footprint">The (approximate) footprint.</param>
    /// <param name="settings">The settings.</param>
    /// <param name="memory">The devices' memory.</param>
    /// <returns>The report and whether it is for the split.</returns>
    public (FitReport Report, bool Split) PlanDownload(ModelFootprint footprint, FitConfiguration settings, IReadOnlyList<DeviceMemory> memory)
    {
        var report = Plan(footprint, settings, memory);
        var device = ResolveDevice(settings.DeviceId);
        if (report.Verdict == FitVerdict.Fits || device?.IsSplit == true || SplitDevice is not { } split)
        {
            return (report, device?.IsSplit == true);
        }

        var splitReport = Plan(footprint, settings with { DeviceId = split.Id }, memory);
        return splitReport.Verdict < report.Verdict ? (splitReport, true) : (report, false);
    }

    /// <summary>
    /// Changes to <paramref name="settings"/> that make the model fit, each with the verdict it leads to: for every kind of change the
    /// smallest one that fits, else the one that improves the most. Empty when it fits as configured. In this order: CPU offload, experts
    /// on disk, a shorter context, a smaller KV cache, one slot, a split over the GPUs.
    /// </summary>
    /// <param name="settings">The settings as configured.</param>
    /// <param name="report">Their plan.</param>
    /// <param name="memory">The devices' memory the plan used.</param>
    /// <param name="estimate">The footprint of the model with given settings; exceptions (other than cancellation and out of memory) skip the candidate.</param>
    /// <param name="cancellationToken">Cancels the estimates.</param>
    /// <param name="shorterContext">Suggest the first of a few halvings of the context that fits (off when the caller shows <see cref="SizeContextAsync"/>'s contexts).</param>
    /// <param name="expertBytes">The routed experts' bytes, 0 for a dense model: a mixture-of-experts model that does not fit memory is offered experts on disk.</param>
    public async Task<IReadOnlyList<FitChange>> SuggestAsync(FitConfiguration settings, FitReport report, IReadOnlyList<DeviceMemory> memory,
        Func<FitConfiguration, CancellationToken, Task<ModelFootprint>> estimate, CancellationToken cancellationToken, bool shorterContext = true,
        long expertBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentNullException.ThrowIfNull(report);
        ArgumentNullException.ThrowIfNull(estimate);
        if (report.FitsOnDevice)
        {
            return [];
        }

        var changes = new List<FitChange>();
        var device = ResolveDevice(settings.DeviceId);

        if (report.Verdict == FitVerdict.NeedsOffload && !report.CpuOffload)
        {
            changes.Add(new FitChange(FitChangeKind.CpuOffload, settings with { CpuOffload = true }, FitVerdict.NeedsOffload, report.Footprint, report));
        }

        if (report.Verdict == FitVerdict.DoesNotFit && expertBytes > 0 && !settings.ExpertsOnDisk && device?.IsGpu == true)
        {
            var disk = settings with { CpuOffload = true, ExpertsOnDisk = true };
            var diskReport = Plan(report.Footprint, disk, memory);
            if (diskReport.ExpertsFromDisk)
            {
                changes.Add(new FitChange(FitChangeKind.ExpertsOnDisk, disk, diskReport.Verdict, report.Footprint, diskReport));
            }
        }

        var shorter = new List<FitConfiguration>();
        for (int context = settings.ContextLength / 2, i = 0; shorterContext && context >= MinSuggestedContext && i < ContextSteps; context /= 2, i++)
        {
            shorter.Add(settings with { ContextLength = context });
        }

        await AddBestAsync(changes, FitChangeKind.ShorterContext, report, memory, shorter, estimate, cancellationToken).ConfigureAwait(false);

        string[] smallerKv = settings.KvCacheType switch
        {
            "f32" => ["f16", "q8_0", "q4_0"],
            "f16" => ["q8_0", "q4_0"],
            "q8_0" or "f8e4m3_b32" or "f8e4m3" => ["q4_0"],
            _ => [],
        };
        await AddBestAsync(changes, FitChangeKind.SmallerKvCache, report, memory, [.. smallerKv.Select(type => settings with { KvCacheType = type })],
            estimate, cancellationToken).ConfigureAwait(false);

        if (settings.Slots > 1)
        {
            await AddBestAsync(changes, FitChangeKind.FewerSlots, report, memory, [settings with { Slots = 1 }], estimate, cancellationToken)
                .ConfigureAwait(false);
        }

        if (device is { IsGpu: true, IsSplit: false } && SplitDevice is { } split)
        {
            var splitSettings = settings with { DeviceId = split.Id };
            var splitReport = Plan(report.Footprint, splitSettings, memory);
            if (splitReport.Verdict < report.Verdict)
            {
                changes.Add(new FitChange(FitChangeKind.Split, splitSettings, splitReport.Verdict, report.Footprint, splitReport));
            }
        }

        return changes;
    }

    /// <summary>
    /// The longest contexts that fit the model with its other settings: on the chosen device, and (on a GPU with system memory to spare)
    /// with CPU offload. A binary search over <see cref="ContextSizer.Candidates"/> needs a few estimates only.
    /// </summary>
    /// <param name="settings">The settings as configured.</param>
    /// <param name="memory">The devices' memory.</param>
    /// <param name="maxContext">The longest context to try (<see cref="ContextSizer.Limit"/>).</param>
    /// <param name="expertBytes">The routed experts' bytes, 0 for a dense model.</param>
    /// <param name="estimate">The footprint of the model with given settings.</param>
    /// <param name="cancellationToken">Cancels the estimates.</param>
    public async Task<ContextFit> SizeContextAsync(FitConfiguration settings, IReadOnlyList<DeviceMemory> memory, int maxContext, long expertBytes,
        Func<FitConfiguration, CancellationToken, Task<ModelFootprint>> estimate, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentNullException.ThrowIfNull(memory);
        ArgumentNullException.ThrowIfNull(estimate);
        var footprints = new Dictionary<int, ModelFootprint>();
        async Task<ModelFootprint> EstimateAsync(int context)
        {
            if (!footprints.TryGetValue(context, out var fp))
            {
                fp = await estimate(settings with { ContextLength = context }, cancellationToken).ConfigureAwait(false);
                footprints[context] = fp;
            }

            return fp;
        }

        var candidates = ContextSizer.Candidates(maxContext, settings.ContextLength);
        var onDevice = settings with { CpuOffload = false };
        int? longest = await ContextSizer.LongestAsync(candidates,
            async context => Plan(await EstimateAsync(context).ConfigureAwait(false), onDevice with { ContextLength = context }, memory).FitsOnDevice).ConfigureAwait(false);
        ModelFootprint? longestFootprint = longest is { } l ? footprints[l] : null;

        bool canOffload = ResolveDevice(settings.DeviceId)?.IsGpu == true && memory.Any(entry => !entry.IsGpu);
        var longer = candidates.Where(context => context > (longest ?? 0)).ToList();
        if (!canOffload || longer.Count == 0)
        {
            return new ContextFit(maxContext, longest, longestFootprint);
        }

        // Contexts that fit memory: experts on disk would make every context "load".
        var offload = settings with { CpuOffload = true, ExpertsOnDisk = false };
        int? withOffload = await ContextSizer.LongestAsync(longer,
            async context => Plan(await EstimateAsync(context).ConfigureAwait(false), offload with { ContextLength = context }, memory).LoadsAsConfigured).ConfigureAwait(false);
        if (withOffload is not { } w)
        {
            return new ContextFit(maxContext, longest, longestFootprint);
        }

        var report = Plan(footprints[w], offload with { ContextLength = w }, memory);
        return new ContextFit(maxContext, longest, longestFootprint, w, footprints[w], FitAdvice.IsExpertOffload(report, expertBytes));
    }

    /// <summary>
    /// Rows that show how far the configured load could go: the longest context on the device and with CPU offload (when they differ from
    /// the configured one), and the other KV cache type (Q8_0 for F16, F16 for any other) when the model fits as configured and that type
    /// changes its size by at least 16 MiB.
    /// </summary>
    /// <param name="settings">The settings as configured.</param>
    /// <param name="report">Their plan.</param>
    /// <param name="contexts">The longest contexts (<see cref="SizeContextAsync"/>).</param>
    /// <param name="memory">The devices' memory the plan used.</param>
    /// <param name="estimate">The footprint of the model with given settings; an exception (other than cancellation and out of memory) drops the KV cache row.</param>
    /// <param name="cancellationToken">Cancels the estimates.</param>
    public async Task<IReadOnlyList<FitChange>> SizingAsync(FitConfiguration settings, FitReport report, ContextFit contexts,
        IReadOnlyList<DeviceMemory> memory, Func<FitConfiguration, CancellationToken, Task<ModelFootprint>> estimate, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentNullException.ThrowIfNull(report);
        ArgumentNullException.ThrowIfNull(contexts);
        ArgumentNullException.ThrowIfNull(estimate);
        var rows = new List<FitChange>();
        if (contexts.OnDevice is { } longest && contexts.OnDeviceFootprint is { } longestFp && longest != settings.ContextLength)
        {
            var candidate = settings with { ContextLength = longest, CpuOffload = false };
            var plan = Plan(longestFp, candidate, memory);
            rows.Add(new FitChange(FitChangeKind.LongestContextOnDevice, candidate, plan.Verdict, longestFp, plan));
        }

        if (contexts.WithOffload is { } offload && contexts.WithOffloadFootprint is { } offloadFp && offload != settings.ContextLength)
        {
            rows.Add(new FitChange(FitChangeKind.LongestContextWithOffload, settings with { ContextLength = offload, CpuOffload = true },
                FitVerdict.NeedsOffload, offloadFp));
        }

        if (report.FitsOnDevice && OtherKvCacheType(settings.KvCacheType) is { } other)
        {
            var candidate = settings with { KvCacheType = other };
            try
            {
                var fp = await estimate(candidate, cancellationToken).ConfigureAwait(false);
                // Caches whose rows are not whole 32-value blocks stay F16: then the type changes nothing worth showing.
                if (Math.Abs(report.Footprint.Total - fp.Total) >= 16L << 20)
                {
                    var plan = Plan(fp, candidate, memory);
                    rows.Add(new FitChange(FitChangeKind.OtherKvCache, candidate, plan.Verdict, fp, plan));
                }
            }
            catch (Exception error) when (error is not (OperationCanceledException or OutOfMemoryException))
            {
                // No row without an estimate.
            }
        }

        return rows;
    }

    /// <summary>The KV cache type <see cref="SizingAsync"/> compares with: Q8_0 for the default F16 cache, F16 for any other known type.</summary>
    /// <param name="type">The configured type.</param>
    public static string? OtherKvCacheType(string type) => type switch
    {
        "f16" => "q8_0",
        "q8_0" or "q4_0" or "f8e4m3_b32" or "f8e4m3" or "f32" => "f16",
        _ => null,
    };

    /// <summary>
    /// Estimates the candidates in order and adds the first that fits on the device (counting automatic unloads), else the first that
    /// improves on the verdict.
    /// </summary>
    private async Task AddBestAsync(List<FitChange> changes, FitChangeKind kind, FitReport report, IReadOnlyList<DeviceMemory> memory,
        IReadOnlyList<FitConfiguration> candidates, Func<FitConfiguration, CancellationToken, Task<ModelFootprint>> estimate, CancellationToken cancellationToken)
    {
        FitChange? improved = null;
        foreach (var candidate in candidates)
        {
            ModelFootprint fp;
            try
            {
                fp = await estimate(candidate, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception error) when (error is not (OperationCanceledException or OutOfMemoryException))
            {
                continue;
            }

            var plan = Plan(fp, candidate, memory);
            if (plan.FitsOnDevice)
            {
                changes.Add(new FitChange(kind, candidate, plan.Verdict, fp, plan));
                return;
            }

            if (improved is null && plan.Verdict < report.Verdict)
            {
                improved = new FitChange(kind, candidate, plan.Verdict, fp, plan);
            }
        }

        if (improved is not null)
        {
            changes.Add(improved);
        }
    }
}
