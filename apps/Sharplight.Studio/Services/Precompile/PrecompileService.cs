using System.Collections.Concurrent;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Storage;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Services.Settings;

namespace Sharplight.Studio.Services.Precompile;

/// <summary>
/// <see cref="IPrecompileService"/> over <see cref="PackagePrecompiler"/> and every registered execution provider (unavailable ones are
/// reported as skipped), compiling with the default load settings so the stored code is what a load from the library asks for.
/// </summary>
internal sealed class PrecompileService(ISettingsService settings, EngineServices engine) : IPrecompileService
{
    private readonly ConcurrentDictionary<string, bool> _busy = new(StringComparer.Ordinal);

    /// <inheritdoc/>
    public bool IsBusy(string path) => _busy.ContainsKey(Path.GetFullPath(path));

    /// <inheritdoc/>
    public Task<PackagePrecompileReport> PrecompileAsync(string path, IProgress<PrecompileProgress> progress, CancellationToken cancellationToken)
        => PrecompileAsync(path, PrecompileTargets.ThisMachine, progress, cancellationToken);

    /// <inheritdoc/>
    public async Task<PackagePrecompileReport> PrecompileAsync(string path, PrecompileTargets targets, IProgress<PrecompileProgress> progress,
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
                var providers = engine.Providers.Discover().Select(p => p.Provider).ToList();
                var profiles = new List<DeviceProfileTarget>();
                var unsupported = new List<SkippedProvider>();
                foreach (var profile in targets.Profiles)
                {
                    if (engine.Providers.TryFindForProfile(profile, out var provider))
                    {
                        profiles.Add(new DeviceProfileTarget(provider, profile));
                    }
                    else
                    {
                        unsupported.Add(new SkippedProvider(profile.Provider, profile.Name, "no execution provider in this Studio generates code for this profile"));
                    }
                }

                // Loads in Studio always have the CPU as fallback, so the offline profiles are compiled with it too.
                using var cpu = OpenCpu();
                var options = CreateOptions(settings.Current, engine.Storage, cpu, log: null, kernels: null);
                var report = await PackagePrecompiler.PrecompileAsync(path, targets.LocalDevices ? providers : [], profiles, options, progress, cancellationToken)
                    .ConfigureAwait(false);
                return unsupported.Count == 0 ? report : report with { Skipped = [.. report.Skipped, .. unsupported] };
            }, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _busy.TryRemove(key, out _);
        }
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
    /// <param name="log">Receives progress messages, or <see langword="null"/>.</param>
    /// <param name="kernels">Receives kernel compilation progress, or <see langword="null"/>.</param>
    public static PrecompileOptions CreateOptions(AppSettings settings, StorageLayout? storage, IComputeDevice? fallback, Action<string>? log, IProgress<LoadProgress>? kernels) => new()
    {
        ContextLength = settings.DefaultLoad.ContextLength,
        BatchTokens = settings.DefaultLoad.BatchTokens,
        Slots = settings.DefaultLoad.Slots,
        DisabledFeatures = settings.DisabledFeatures,
        FallbackDevice = fallback,
        UseUserKernelCache = settings.UseCompilationCache,
        Storage = storage,
        Log = log,
        Progress = kernels,
    };

    private IComputeDevice? OpenCpu()
    {
        return engine.Providers.TryFind("cpu", out var provider) ? provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions { Storage = engine.Storage }) : null;
    }
}
