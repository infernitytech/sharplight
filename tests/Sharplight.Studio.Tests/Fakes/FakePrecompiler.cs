using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Studio.Services.Precompile;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// Precompiles nothing: reports the scripted progress, then completes with <see cref="Report"/> (or waits for <see cref="Gate"/> when
/// set, so tests can look at the state while it runs). <see cref="Run"/> replaces the whole behavior (e.g. a real precompilation).
/// </summary>
internal sealed class FakePrecompiler : IPrecompileService
{
    private readonly HashSet<string> _busy = new(StringComparer.Ordinal);

    public List<string> Calls { get; } = [];

    /// <summary>The targets of every call, in call order (<see cref="PrecompileTargets.ThisMachine"/> for the plain overload).</summary>
    public List<PrecompileTargets> Targets { get; } = [];

    public List<KnownDevice> Known { get; } = [];

    /// <summary>Builds the profile of a known model; the default names it after the model and records the driver as its code target.</summary>
    public Func<KnownDevice, KnownDeviceOptions, DeviceProfile> CreateKnown { get; set; } = (device, options) => new DeviceProfile
    {
        Provider = device.Provider,
        Name = device.Name,
        CodeTarget = "driver-" + (options.Driver ?? "default"),
        SubgroupSize = 32,
        MaxSharedMemory = 49152,
        Features = [.. options.OptionalFeatures.Order(StringComparer.Ordinal)],
    };

    public Func<DeviceProfile, bool> CompilesFor { get; set; } = _ => true;

    public List<PrecompileProgress> Steps { get; } = [];

    public TaskCompletionSource? Gate { get; set; }

    public Func<string, IProgress<PrecompileProgress>, CancellationToken, Task<PackagePrecompileResult>>? Run { get; set; }

    /// <summary>Replaces the whole behavior with the targets at hand (e.g. the real <c>PrecompileService</c>); checked before <see cref="Run"/>.</summary>
    public Func<string, PrecompileTargets, IProgress<PrecompileProgress>, CancellationToken, Task<PackagePrecompileResult>>? RunTargets { get; set; }

    public PackagePrecompileResult Report { get; set; } = new("", [], [], [], [], 0, 0, TimeSpan.Zero);

    public bool IsBusy(string path)
    {
        lock (_busy)
        {
            return _busy.Contains(path);
        }
    }

    public Task<PackagePrecompileResult> PrecompileAsync(string path, IProgress<PrecompileProgress> progress, CancellationToken cancellationToken)
        => PrecompileAsync(path, PrecompileTargets.ThisMachine, progress, cancellationToken);

    public IReadOnlyList<KnownDevice> KnownDevices() => Known;

    public DeviceProfile CreateKnownProfile(KnownDevice device, KnownDeviceOptions options) => CreateKnown(device, options);

    public bool CanCompileFor(DeviceProfile profile) => CompilesFor(profile);

    /// <summary>What <see cref="CheckArtifactsAsync"/> returns for a package path (default: no device checked).</summary>
    public Func<string, PackageArtifactCheck> ArtifactCheck { get; set; } = _ => new PackageArtifactCheck([], []);

    /// <summary>The set ids and compact flag of every prune, in call order.</summary>
    public List<(string Path, IReadOnlySet<string> SetIds, bool Compact)> Prunes { get; } = [];

    /// <summary>Replaces <see cref="ArtifactCheck"/> with an asynchronous check (e.g. the real <c>PrecompileService</c>'s) when set.</summary>
    public Func<string, CancellationToken, Task<PackageArtifactCheck>>? RunCheck { get; set; }

    public Task<PackageArtifactCheck> CheckArtifactsAsync(string path, CancellationToken cancellationToken)
        => RunCheck is not null ? RunCheck(path, cancellationToken) : Task.FromResult(ArtifactCheck(path));

    /// <summary>Records the call and prunes the real file (<see cref="PrecompileService.Prune"/>).</summary>
    public Task<ArtifactPruneResult> PruneArtifactSetsAsync(string path, IReadOnlySet<string> setIds, bool compact, CancellationToken cancellationToken)
    {
        Prunes.Add((path, setIds, compact));
        return Task.FromResult(PrecompileService.Prune(TestHost.Packages, path, setIds, compact, cancellationToken));
    }

    public async Task<PackagePrecompileResult> PrecompileAsync(string path, PrecompileTargets targets, IProgress<PrecompileProgress> progress,
        CancellationToken cancellationToken)
    {
        Calls.Add(path);
        Targets.Add(targets);
        lock (_busy)
        {
            _busy.Add(path);
        }

        try
        {
            if (RunTargets is not null)
            {
                return await RunTargets(path, targets, progress, cancellationToken);
            }

            if (Run is not null)
            {
                return await Run(path, progress, cancellationToken);
            }

            foreach (var step in Steps)
            {
                progress.Report(step);
            }

            if (Gate is not null)
            {
                await Gate.Task.WaitAsync(cancellationToken);
            }

            return Report with { PackagePath = path };
        }
        finally
        {
            lock (_busy)
            {
                _busy.Remove(path);
            }
        }
    }
}
