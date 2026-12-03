using System.Collections.Concurrent;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Storage;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Services.Settings;

namespace Sharplight.Studio.Services.Precompile;

/// <summary>
/// <see cref="IPrecompileService"/> over <see cref="PackageTools.PrecompileAsync"/> and every registered execution provider (unavailable ones are
/// reported as skipped), compiling with the default load settings so the stored code is what a load from the library asks for.
/// </summary>
internal sealed class PrecompileService(ISettingsService settings, EngineServices engine) : IPrecompileService
{
    private const string CpuProviderName = "cpu";

    private readonly ConcurrentDictionary<string, bool> _busy = new(StringComparer.Ordinal);

    /// <inheritdoc/>
    public bool IsBusy(string path) => _busy.ContainsKey(Path.GetFullPath(path));

    /// <inheritdoc/>
    public Task<PackagePrecompileResult> PrecompileAsync(string path, IProgress<PrecompileProgress> progress, CancellationToken cancellationToken)
        => PrecompileAsync(path, PrecompileTargets.ThisMachine, progress, cancellationToken);

    /// <inheritdoc/>
    public async Task<PackagePrecompileResult> PrecompileAsync(string path, PrecompileTargets targets, IProgress<PrecompileProgress> progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(targets);
        var key = Path.GetFullPath(path);
        if (!_busy.TryAdd(key, true))
        {
            throw new InvalidOperationException($"{path} is already being precompiled.");
        }

        try
        {
            return await Task.Run(async () =>
            {
                var precompileTargets = targets.LocalDevices
                    ? engine.Providers.Discover().Select(p => PrecompileTarget.AllDevices(p.Provider)).ToList()
                    : [];
                var unsupported = new List<SkippedProvider>();
                foreach (var profile in targets.Profiles)
                {
                    if (engine.Providers.TryFindForProfile(profile, out var provider))
                    {
                        precompileTargets.Add(PrecompileTarget.Profile(provider, profile));
                    }
                    else
                    {
                        unsupported.Add(new SkippedProvider(profile.Provider, profile.Name, "no execution provider in this Studio generates code for this profile"));
                    }
                }

                // Loads in Studio always have the CPU as fallback, so the offline profiles are compiled with it too.
                using var cpu = OpenCpu();
                var options = CreateOptions(settings.Current, engine.Storage, cpu);
                // The view shows the stages (with kernel counts); the run's plain messages are not shown.
                var stages = new SynchronousProgress<PackageProgress>(update =>
                {
                    if (update is PrecompileProgress stage)
                    {
                        progress.Report(stage);
                    }
                });
                var report = await engine.Packages.PrecompileAsync(path, precompileTargets, options, stages, cancellationToken).ConfigureAwait(false);
                return unsupported.Count == 0 ? report : report with { Skipped = [.. report.Skipped, .. unsupported] };
            }, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _busy.TryRemove(key, out _);
        }
    }

    /// <inheritdoc/>
    public Task<PackageArtifactCheck> CheckArtifactsAsync(string path, CancellationToken cancellationToken)
        => Task.Run(() => CheckArtifacts(path, cancellationToken), cancellationToken);

    /// <inheritdoc/>
    public async Task<ArtifactPruneResult> PruneArtifactSetsAsync(string path, IReadOnlySet<string> setIds, bool compact, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(setIds);
        var key = Path.GetFullPath(path);
        if (!_busy.TryAdd(key, true))
        {
            throw new InvalidOperationException($"{path} is being precompiled.");
        }

        try
        {
            return await Task.Run(() => Prune(engine.Packages, path, setIds, compact, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _busy.TryRemove(key, out _);
        }
    }

    /// <summary>Removes the sets <paramref name="setIds"/> names and, when asked and anything was removed, compacts the file.</summary>
    /// <param name="packages">The package operations.</param>
    /// <param name="path">The package.</param>
    /// <param name="setIds">Ids of the sets to remove.</param>
    /// <param name="compact">Whether to compact afterwards.</param>
    /// <param name="cancellationToken">Checked before writing.</param>
    public static ArtifactPruneResult Prune(PackageTools packages, string path, IReadOnlySet<string> setIds, bool compact, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int removed = setIds.Count == 0 ? 0 : packages.RemoveArtifactSets(path, (id, _) => setIds.Contains(id), cancellationToken: cancellationToken);
        if (removed == 0 || !compact)
        {
            return new ArtifactPruneResult(removed, 0, false);
        }

        return new ArtifactPruneResult(removed, packages.Compact(path, cancellationToken: cancellationToken), true);
    }

    private PackageArtifactCheck CheckArtifacts(string path, CancellationToken cancellationToken)
    {
        var modelSets = ModelPackage.Inspect(path).ArtifactSets.Select(s => s.Descriptor).ToList();
        var reports = new List<ArtifactCompatibilityReport>();
        var skipped = new List<string>();
        foreach (var (provider, availability) in engine.Providers.Discover())
        {
            // The CPU keeps no precompiled artifacts.
            if (!availability.IsAvailable || provider.Name == CpuProviderName)
            {
                continue;
            }

            IReadOnlyList<DeviceInfo> devices;
            try
            {
                devices = provider.GetDevices();
            }
            catch (Exception error)
            {
                skipped.Add($"{provider.Name}: {error.Message}");
                continue;
            }

            foreach (var info in devices)
            {
                cancellationToken.ThrowIfCancellationRequested();
                try
                {
                    using var device = provider.OpenDevice(info, new DeviceOptions { Storage = engine.Storage });
                    if (device.ArtifactTargets.Count > 0)
                    {
                        reports.Add(ArtifactCompatibility.Check(device, modelSets, includeStore: true));
                    }
                }
                catch (Exception error) when (error is not OperationCanceledException)
                {
                    skipped.Add($"{info.Provider}:{info.Index} {info.Name}: {error.Message}");
                }
            }
        }

        return new PackageArtifactCheck(reports, skipped);
    }

    /// <inheritdoc/>
    public IReadOnlyList<KnownDevice> KnownDevices() => engine.Providers.KnownDevices();

    /// <inheritdoc/>
    public DeviceProfile CreateKnownProfile(KnownDevice device, KnownDeviceOptions options)
    {
        ArgumentNullException.ThrowIfNull(device);
        return engine.Providers.TryCreateKnownProfile(device.Provider, device.Id, options, out var profile)
            ? profile
            : throw new ArgumentException($"No registered provider describes {device.QualifiedId}.", nameof(device));
    }

    /// <inheritdoc/>
    public bool CanCompileFor(DeviceProfile profile) => engine.Providers.TryFindForProfile(profile, out _);

    /// <summary>
    /// The options library models are precompiled with (after a download too): the default load settings (context, batch, slots), the
    /// disabled device features, and the per-user compilation cache when it is on (faster; the stored sets still hold only the model's code).
    /// </summary>
    /// <param name="settings">The app settings.</param>
    /// <param name="storage">The storage layout the compiling devices keep their caches in (<see cref="EngineServices.Storage"/>), or null for this process's.</param>
    /// <param name="fallback">Device for ops an accelerator cannot run in non-LLM graphs (the CPU), or <see langword="null"/>.</param>
    public static PrecompileOptions CreateOptions(AppSettings settings, StorageLayout? storage, IComputeDevice? fallback) => new()
    {
        ContextLength = settings.DefaultLoad.ContextLength,
        BatchTokens = settings.DefaultLoad.BatchTokens,
        Slots = settings.DefaultLoad.Slots,
        DisabledFeatures = new HashSet<string>(settings.DisabledFeatures, StringComparer.OrdinalIgnoreCase),
        FallbackDevice = fallback,
        UseUserKernelCache = settings.UseCompilationCache,
        Storage = storage,
    };

    private IComputeDevice? OpenCpu()
    {
        return engine.Providers.TryFind("cpu", out var provider) ? provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions { Storage = engine.Storage }) : null;
    }
}
