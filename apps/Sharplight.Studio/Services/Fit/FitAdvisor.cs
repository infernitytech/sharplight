using System.Globalization;
using Sharplight.Hosting.Fit;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Services.Settings;

namespace Sharplight.Studio.Services.Fit;

/// <summary>
/// Fit estimates for the views: builds <see cref="FitQuery"/>s from the runtime's devices, resident models and the residency
/// settings, plans them with <see cref="FitPlanner"/>, and finds changes that make a model fit (shorter context, smaller KV cache,
/// fewer slots, CPU offload, splitting over the GPUs, a smaller quantization in the library).
/// </summary>
internal sealed class FitAdvisor
{
    private readonly IModelRuntime _runtime;
    private readonly ISettingsService _settings;
    private readonly DeviceMemoryWatch? _memory;

    /// <param name="runtime">The devices, resident models and footprint estimates.</param>
    /// <param name="settings">The residency reserve and the default load settings.</param>
    /// <param name="memory">The shared memory figures, refreshed by every read here; null reads the runtime directly.</param>
    public FitAdvisor(IModelRuntime runtime, ISettingsService settings, DeviceMemoryWatch? memory = null)
    {
        _runtime = runtime;
        _settings = settings;
        _memory = memory;
    }

    /// <summary>The advisor of <paramref name="services"/>, reading memory through their shared <see cref="DeviceMemoryWatch"/>.</summary>
    /// <param name="services">The services.</param>
    public static FitAdvisor For(StudioServices services) => new(services.Runtime, services.Settings, services.Memory);

    /// <summary>
    /// Memory kept free on devices whose memory figures carry no reserve of their own (<see cref="DeviceMemory.ReserveBytes"/>, which the runtime
    /// sets per device): the configured reserve, else 1 GiB.
    /// </summary>
    public long ReserveBytes => _settings.Current.Residency.ReserveFor(0);

    /// <summary>The device a load with <paramref name="deviceId"/> goes to (the runtime's default when it names none it knows).</summary>
    /// <param name="deviceId">The device id of the load settings.</param>
    public ComputeDeviceOption? ResolveDevice(string? deviceId)
        => _runtime.Devices.FirstOrDefault(device => device.Id == deviceId) ?? _runtime.Devices.FirstOrDefault();

    /// <summary>The memory of every physical device now.</summary>
    /// <param name="cancellationToken">Cancels the query.</param>
    public Task<IReadOnlyList<DeviceMemory>> GetMemoryAsync(CancellationToken cancellationToken)
        => _memory?.RefreshAsync(cancellationToken) ?? ReadMemoryAsync(cancellationToken);

    /// <summary>
    /// Reads the memory of every physical device now and passes it to <paramref name="use"/>; false when reading or using it failed (a page
    /// then shows no fit badges).
    /// </summary>
    /// <param name="use">Rates the page's models against the memory.</param>
    public async Task<bool> TryUseMemoryAsync(Action<IReadOnlyList<DeviceMemory>> use)
    {
        try
        {
            use(await GetMemoryAsync(CancellationToken.None));
            return true;
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            return false;
        }
    }

    private async Task<IReadOnlyList<DeviceMemory>> ReadMemoryAsync(CancellationToken cancellationToken)
    {
        var mode = _settings.Current.Residency.FitMemoryMode;
        var memory = await _runtime.GetDeviceMemoryAsync(_settings.Current.DisabledFeatures, cancellationToken).ConfigureAwait(false);
        return [.. memory.Select(entry => entry.In(mode))];
    }

    /// <summary>The provider-neutral planner for the runtime's devices, resident models and the reserve now.</summary>
    /// <param name="memory">The devices' memory (resolves the GPUs of split residents).</param>
    public FitSuggestions Fit(IReadOnlyList<DeviceMemory> memory)
        => new([.. _runtime.Devices.Select(Device)], [.. _runtime.LoadedModels.Select(model => Usage(model, memory))], ReserveBytes);

    /// <summary>The provider-neutral form of <paramref name="option"/>.</summary>
    /// <param name="option">A device of the load options.</param>
    public static FitDevice Device(ComputeDeviceOption option) => new(option.Id, option.IsGpu, option.IsSplit, option.IsUnified, option.SplitIds);

    /// <summary>
    /// The fit-relevant part of <paramref name="settings"/>. The planner needs a concrete KV cache type: an Auto setting becomes
    /// <paramref name="autoKvCacheType"/> (the type the model gets, <see cref="IModelRuntime.ResolveKvCacheTypeAsync"/>), else f16.
    /// </summary>
    /// <param name="settings">Load settings.</param>
    /// <param name="autoKvCacheType">The KV cache type an Auto load of the model builds, when known.</param>
    public static FitConfiguration ToFit(LoadSettings settings, string? autoKvCacheType = null) => new(settings.DeviceId, settings.ContextLength,
        settings.ConcreteKvCacheType(autoKvCacheType), settings.Slots, settings.CpuOffload, settings.ExpertsOnDisk);

    /// <summary>
    /// <paramref name="settings"/> with <paramref name="fit"/>'s values applied. An Auto KV cache stays Auto unless <paramref name="fit"/> changes
    /// the type it stands for (<paramref name="autoKvCacheType"/>, as <see cref="ToFit"/> made it concrete).
    /// </summary>
    /// <param name="settings">Load settings.</param>
    /// <param name="fit">The changed fit settings.</param>
    /// <param name="autoKvCacheType">The KV cache type <see cref="ToFit"/> used for an Auto setting.</param>
    public static LoadSettings Apply(LoadSettings settings, FitConfiguration fit, string? autoKvCacheType = null) => settings with
    {
        DeviceId = fit.DeviceId,
        ContextLength = fit.ContextLength,
        KvCacheType = settings.IsAutoKvCache && fit.KvCacheType == settings.ConcreteKvCacheType(autoKvCacheType) ? settings.KvCacheType : fit.KvCacheType,
        Slots = fit.Slots,
        CpuOffload = fit.CpuOffload,
        ExpertsOnDisk = fit.ExpertsOnDisk,
    };

    private Func<FitConfiguration, CancellationToken, Task<ModelFootprint>> Estimator(ModelLoadRequest request, string? autoKvCacheType)
        => (fit, cancellationToken) => _runtime.EstimateFootprintAsync(request with { Settings = Apply(request.Settings, fit, autoKvCacheType) }, cancellationToken);

    /// <summary>The KV cache type an Auto load of <paramref name="request"/> builds; null for explicit types and when the model cannot be read.</summary>
    private async Task<string?> AutoKvCacheTypeAsync(ModelLoadRequest request, CancellationToken cancellationToken)
    {
        if (!request.Settings.IsAutoKvCache)
        {
            return null;
        }

        try
        {
            return await _runtime.ResolveKvCacheTypeAsync(request, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception error) when (error is not (OperationCanceledException or OutOfMemoryException))
        {
            // The estimates fall back to f16.
            return null;
        }
    }

    /// <summary>The query for loading a model of <paramref name="footprint"/> with <paramref name="settings"/>.</summary>
    /// <param name="footprint">The estimated footprint.</param>
    /// <param name="settings">The load settings (device and CPU offload).</param>
    /// <param name="memory">The devices' memory.</param>
    public FitQuery Query(ModelFootprint footprint, LoadSettings settings, IReadOnlyList<DeviceMemory> memory)
        => Fit(memory).Query(footprint, ToFit(settings), memory);

    /// <summary>The GPU memory a model could use (<see cref="FitSuggestions.GpuBytes"/>).</summary>
    /// <param name="memory">The devices' memory.</param>
    public long GpuBytes(IReadOnlyList<DeviceMemory> memory) => Fit(memory).GpuBytes(memory);

    /// <summary>The usable system memory: the largest of the non-GPU devices' <see cref="DeviceMemory.UsableBytes"/>, 0 without one.</summary>
    /// <param name="memory">The devices' memory.</param>
    public static long SystemBytes(IReadOnlyList<DeviceMemory> memory)
        => memory.Where(device => !device.IsGpu).Select(device => device.UsableBytes).DefaultIfEmpty(0).Max();

    /// <summary>Plans loading a model of <paramref name="footprint"/> with <paramref name="settings"/>.</summary>
    /// <param name="footprint">The estimated footprint.</param>
    /// <param name="settings">The load settings.</param>
    /// <param name="memory">The devices' memory.</param>
    public FitReport Plan(ModelFootprint footprint, LoadSettings settings, IReadOnlyList<DeviceMemory> memory)
        => FitPlanner.Plan(Query(footprint, settings, memory));

    /// <summary>
    /// Plans a model that is not downloaded yet for the default load settings (with CPU offload, to tell how much would run on the CPU):
    /// on the default device, or split over every GPU when that fits better (<see cref="FitSuggestions.PlanDownload"/>).
    /// </summary>
    /// <param name="footprint">The approximate footprint (<see cref="DownloadEstimate"/>).</param>
    /// <param name="memory">The devices' memory.</param>
    /// <returns>The report and whether it is for the split over every GPU.</returns>
    public (FitReport Report, bool Split) PlanDownload(ModelFootprint footprint, IReadOnlyList<DeviceMemory> memory)
        => Fit(memory).PlanDownload(footprint, ToFit(_settings.Current.DefaultLoad with { CpuOffload = true }), memory);

    /// <summary>
    /// Changes to <paramref name="request"/> that make the model fit, each with the verdict it leads to (<see cref="FitSuggestions.SuggestAsync"/>),
    /// worded for the views, plus a smaller quantization of the same model in the library. Empty when it fits as configured.
    /// </summary>
    /// <param name="request">The load as configured.</param>
    /// <param name="report">Its plan.</param>
    /// <param name="memory">The devices' memory the plan used.</param>
    /// <param name="entry">The library model being loaded, or null.</param>
    /// <param name="library">The library, for smaller quantizations of the same model.</param>
    /// <param name="cancellationToken">Cancels the estimates.</param>
    /// <param name="contexts">
    /// The longest contexts that fit (<see cref="SizeContextAsync"/>), when the caller shows them (<see cref="SizingAsync"/>): then no shorter
    /// context is suggested here. Null suggests the first of a few halvings of the context that fits.
    /// </param>
    /// <param name="expertBytes">The routed experts' bytes, 0 for a dense model: a mixture-of-experts model that does not fit memory is offered experts on disk.</param>
    public async Task<IReadOnlyList<FitSuggestion>> SuggestAsync(ModelLoadRequest request, FitReport report, IReadOnlyList<DeviceMemory> memory,
        LibraryEntry? entry, IReadOnlyList<LibraryEntry> library, CancellationToken cancellationToken, ContextFit? contexts = null, long expertBytes = 0)
    {
        if (report.FitsOnDevice)
        {
            return [];
        }

        var settings = request.Settings;
        var fit = Fit(memory);
        var auto = await AutoKvCacheTypeAsync(request, cancellationToken).ConfigureAwait(false);
        var changes = await fit.SuggestAsync(ToFit(settings, auto), report, memory, Estimator(request, auto), cancellationToken, shorterContext: contexts is null,
            expertBytes).ConfigureAwait(false);
        var suggestions = new List<FitSuggestion>(changes.Count + 1);
        foreach (var change in changes)
        {
            string text = change.Kind switch
            {
                FitChangeKind.CpuOffload => $"Turn on CPU offload · about {Percent(change.Report!.CpuShare)} runs on the CPU",
                FitChangeKind.ExpertsOnDisk => $"Read experts from disk · about {ByteFormat.Format(DiskBytes(change.Report!))} stay on disk, slow",
                FitChangeKind.ShorterContext => $"Context of {Tokens(change.Settings.ContextLength)} tokens · needs about {ByteFormat.Format(change.Footprint.Total)}",
                FitChangeKind.SmallerKvCache => $"{change.Settings.KvCacheType.ToUpperInvariant()} KV cache · needs about {ByteFormat.Format(change.Footprint.Total)}",
                FitChangeKind.FewerSlots => $"One parallel slot · needs about {ByteFormat.Format(change.Footprint.Total)}",
                FitChangeKind.Split => $"Split over all {FitSuggestions.SplitMembers(fit.SplitDevice!, memory).Count} GPUs",
                _ => change.Kind.ToString(),
            };
            suggestions.Add(new FitSuggestion(text, change.Verdict, Apply(settings, change.Settings, auto)));
        }

        if (entry is not null)
        {
            AddSmallerVariant(suggestions, report, settings, memory, entry, library);
        }

        return suggestions;
    }

    /// <summary>
    /// The longest contexts that fit <paramref name="request"/>'s model with its other settings (<see cref="FitSuggestions.SizeContextAsync"/>):
    /// every candidate is sized by the engine (<see cref="IModelRuntime.EstimateFootprintAsync"/>).
    /// </summary>
    /// <param name="request">The load as configured.</param>
    /// <param name="memory">The devices' memory.</param>
    /// <param name="maxContext">The longest context to try (<see cref="ContextSizer.Limit"/>).</param>
    /// <param name="expertBytes">The routed experts' bytes (<see cref="IModelRuntime.EstimateExpertBytesAsync"/>), 0 for a dense model.</param>
    /// <param name="cancellationToken">Cancels the estimates.</param>
    public async Task<ContextFit> SizeContextAsync(ModelLoadRequest request, IReadOnlyList<DeviceMemory> memory, int maxContext, long expertBytes,
        CancellationToken cancellationToken)
    {
        var auto = await AutoKvCacheTypeAsync(request, cancellationToken).ConfigureAwait(false);
        return await Fit(memory).SizeContextAsync(ToFit(request.Settings, auto), memory, maxContext, expertBytes, Estimator(request, auto), cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Rows that show how far the configured load could go (<see cref="FitSuggestions.SizingAsync"/>): the longest context on the device and
    /// with CPU offload (when they differ from the configured one), and the other KV cache type (F16 against Q8_0) when the model fits as
    /// configured and that type changes its size.
    /// </summary>
    /// <param name="request">The load as configured.</param>
    /// <param name="report">Its plan.</param>
    /// <param name="contexts">The longest contexts (<see cref="SizeContextAsync"/>).</param>
    /// <param name="memory">The devices' memory the plan used.</param>
    /// <param name="cancellationToken">Cancels the estimates.</param>
    public async Task<IReadOnlyList<FitSuggestion>> SizingAsync(ModelLoadRequest request, FitReport report, ContextFit contexts,
        IReadOnlyList<DeviceMemory> memory, CancellationToken cancellationToken)
    {
        var settings = request.Settings;
        var auto = await AutoKvCacheTypeAsync(request, cancellationToken).ConfigureAwait(false);
        var changes = await Fit(memory).SizingAsync(ToFit(settings, auto), report, contexts, memory, Estimator(request, auto), cancellationToken).ConfigureAwait(false);
        string target = report.Devices.Count switch
        {
            1 when report.Devices[0].Device.IsGpu => $"on {report.Devices[0].Device.Name}",
            1 => "in system memory",
            var count and > 1 => $"on {count} GPUs",
            _ => "on the device",
        };
        var rows = new List<FitSuggestion>(changes.Count);
        foreach (var change in changes)
        {
            string text = change.Kind switch
            {
                FitChangeKind.LongestContextOnDevice => $"Up to {Tokens(change.Settings.ContextLength)} tokens {target} · needs about {ByteFormat.Format(change.Footprint.Total)}",
                FitChangeKind.LongestContextWithOffload =>
                    $"Up to {Tokens(change.Settings.ContextLength)} tokens with {(contexts.ExpertOffload ? "CPU expert offload" : "CPU offload")} · needs about {ByteFormat.Format(change.Footprint.Total)}",
                FitChangeKind.OtherKvCache => $"{KvName(change.Settings.KvCacheType)} KV cache · needs about {ByteFormat.Format(change.Footprint.Total)} ({Delta(report.Footprint.Total - change.Footprint.Total)})",
                _ => change.Kind.ToString(),
            };
            rows.Add(new FitSuggestion(text, change.Verdict, Apply(settings, change.Settings, auto)));
        }

        return rows;
    }

    private static string Delta(long delta) => delta > 0 ? $"{ByteFormat.Format(delta)} less" : $"{ByteFormat.Format(-delta)} more";

    /// <summary>The offload of <paramref name="report"/> moves only routed experts (<see cref="FitAdvice.IsExpertOffload"/>).</summary>
    /// <param name="report">A plan with <see cref="FitVerdict.NeedsOffload"/>.</param>
    /// <param name="expertBytes">The routed experts' bytes, 0 for a dense model.</param>
    public static bool IsExpertOffload(FitReport report, long expertBytes) => FitAdvice.IsExpertOffload(report, expertBytes);

    /// <summary>The read speed assumed for experts on disk (<see cref="FitAdvice.AssumedDiskBytesPerSecond"/>).</summary>
    public const double AssumedDiskBytesPerSecond = FitAdvice.AssumedDiskBytesPerSecond;

    /// <summary>The bytes of routed experts a plan leaves on disk (<see cref="FitAdvice.DiskBytes"/>).</summary>
    /// <param name="report">A plan with <see cref="FitReport.ExpertsFromDisk"/>.</param>
    public static long DiskBytes(FitReport report) => FitAdvice.DiskBytes(report);

    /// <summary>A rough decode speed with experts on disk, in tokens per second (<see cref="FitAdvice.DiskTokensPerSecond"/>).</summary>
    /// <param name="report">The plan.</param>
    /// <param name="activeShare">Experts per token / experts (<see cref="IModelRuntime.EstimateExpertActiveShareAsync"/>).</param>
    /// <param name="bytesPerSecond">The drive's read speed.</param>
    public static double? DiskTokensPerSecond(FitReport report, double activeShare, double bytesPerSecond = AssumedDiskBytesPerSecond)
        => FitAdvice.DiskTokensPerSecond(report, activeShare, bytesPerSecond);

    private static string KvName(string type) => type == "f16" ? "F16" : type.ToUpperInvariant();

    private static string Tokens(int context) => context.ToString("N0", CultureInfo.InvariantCulture);

    /// <summary>A smaller quantization of the same repository in the library: the largest that fits, else the smallest.</summary>
    private void AddSmallerVariant(List<FitSuggestion> suggestions, FitReport report, LoadSettings settings, IReadOnlyList<DeviceMemory> memory,
        LibraryEntry entry, IReadOnlyList<LibraryEntry> library)
    {
        if (entry.Manifest is not { } manifest || entry.SizeBytes <= 0)
        {
            return;
        }

        var smaller = library
            .Where(other => other.Manifest?.Repository == manifest.Repository && other.Path != entry.Path && other.SizeBytes > 0 && other.SizeBytes < entry.SizeBytes)
            .OrderByDescending(other => other.SizeBytes)
            .Select(other =>
            {
                // Weights scale with the file; the KV cache and activations stay.
                var fp = report.Footprint;
                var scaled = fp with { WeightBytes = (long)(fp.WeightBytes * ((double)other.SizeBytes / entry.SizeBytes)) };
                return (Entry: other, Footprint: scaled, Report: Plan(scaled, settings, memory));
            })
            .ToList();
        var best = smaller.FirstOrDefault(candidate => candidate.Report.FitsOnDevice);
        if (best.Entry is null)
        {
            best = smaller.Where(candidate => candidate.Report.Verdict < report.Verdict).OrderBy(candidate => candidate.Report.Verdict).FirstOrDefault();
        }

        if (best.Entry is not null)
        {
            var name = best.Entry.Quantization ?? best.Entry.Id;
            suggestions.Add(new FitSuggestion($"Load {name} instead ({ByteFormat.Format(best.Entry.SizeBytes)}) · needs about {ByteFormat.Format(best.Footprint.Total)}",
                best.Report.Verdict, Variant: best.Entry));
        }
    }

    private static ResidentUsage Usage(ILoadedModel model, IReadOnlyList<DeviceMemory> memory)
    {
        IReadOnlyList<string> devices = model.Device.IsSplit ? [.. FitSuggestions.SplitMembers(Device(model.Device), memory).Select(gpu => gpu.Id)] : [model.Device.Id];
        bool resident = model.State is ResidentState.Ready or ResidentState.Busy;
        bool evictable = resident && !model.IsPinned && model.ActiveRequests == 0 && model.State == ResidentState.Ready;
        return new ResidentUsage(model.Id, devices, resident ? model.ResidentBytes : 0, evictable, model.LastUsed);
    }

    /// <summary><c>35 %</c> (with a non-breaking space), at least 1 %.</summary>
    public static string Percent(double share) => $"{Math.Max(1, Math.Round(share * 100)).ToString("F0", CultureInfo.InvariantCulture)}\u00A0%";
}
