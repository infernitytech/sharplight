using System.Diagnostics;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// One run of <see cref="PackagePrecompiler"/>: keeps the package open (its stored sets are reused and compared), runs the two stages
/// per device with sharing between identical devices, and writes every new set in one append at the end.
/// </summary>
internal sealed class PrecompileSession : IDisposable
{
    private const string TemporaryCachePrefix = "sharplight-precompile-";

    private readonly string _path;
    private readonly PrecompileOptions _options;
    private readonly IProgress<PrecompileProgress>? _progress;
    private readonly CancellationToken _cancellationToken;
    private readonly ModelSource _source;
    private readonly string? _temporaryCache;
    private readonly Stopwatch _stopwatch = Stopwatch.StartNew();
    /// <summary>Portable sets by code-tier descriptor id, with the device they were produced for.</summary>
    private readonly Dictionary<string, (PortableCodeSet Set, string Device)> _portable = new(StringComparer.Ordinal);
    /// <summary>Device sets by device code identity (<see cref="CompilationArtifacts.DeviceCodeIdentity"/>), with the device they were produced on.</summary>
    private readonly Dictionary<string, (DeviceCodeSet Set, string Device)> _deviceCode = new(StringComparer.Ordinal);
    private readonly List<DevicePrecompileResult> _results = [];
    private readonly List<SkippedProvider> _skipped = [];
    /// <summary>The error of the first failed device or profile (<see cref="SkippedProvider.Failed"/>), for callers that compile one target.</summary>
    private Exception? _firstFailure;

    public PrecompileSession(string path, PrecompileOptions options, IProgress<PrecompileProgress>? progress, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        _path = path;
        _options = options;
        _progress = progress;
        _cancellationToken = cancellationToken;
        _source = new ModelPackageImporter().Open(path);
        // A fresh kernel cache directory: every kernel is generated from scratch (reproducible), unless the user cache is wanted.
        _temporaryCache = options.UseUserKernelCache ? null : Directory.CreateTempSubdirectory(TemporaryCachePrefix).FullName;
    }

    private bool StoresCode => _options.Tiers is null || _options.Tiers.Contains(ArtifactTiers.Code);

    private bool WantsDeviceCode => _options.Tiers is null || _options.Tiers.Contains(ArtifactTiers.Binary);

    /// <summary>Every device of <paramref name="provider"/>; an unavailable provider is reported as skipped.</summary>
    public async Task CompileProviderAsync(IExecutionProvider provider)
    {
        var availability = Safe(provider.CheckAvailability, ProviderAvailability.Unavailable);
        if (!availability.IsAvailable)
        {
            Skip(provider.Name, "", availability.Reason.Length > 0 ? availability.Reason : "not available");
            return;
        }

        var devices = Safe(provider.GetDevices, _ => []);
        if (devices.Count == 0)
        {
            Skip(provider.Name, "", "no devices");
            return;
        }

        foreach (var device in devices)
        {
            await CompileDeviceAsync(provider, device).ConfigureAwait(false);
        }
    }

    /// <summary>Both stages for one device; a device that fails (driver error, ...) is reported as skipped.</summary>
    public async Task CompileDeviceAsync(IExecutionProvider provider, DeviceInfo info)
    {
        _cancellationToken.ThrowIfCancellationRequested();
        Report(provider.Name, info.Name, PrecompileStage.Opening, $"Opening {info}");
        IComputeDevice device;
        try
        {
            device = provider.OpenDevice(info, DeviceOptions(includeCache: false));
        }
        catch (Exception error) when (IsDeviceFailure(error))
        {
            Fail(provider.Name, info.Name, $"cannot open the device: {error.Message}", error);
            return;
        }

        using (device)
        {
            try
            {
                await CompileOpenedDeviceAsync(provider, device).ConfigureAwait(false);
            }
            catch (Exception error) when (IsDeviceFailure(error))
            {
                Fail(provider.Name, info.Name, $"failed: {error.Message}", error);
            }
        }
    }

    /// <summary>
    /// The portable stage for a profile (no device), and the device stage too where the provider compiles device code without the
    /// device (<see cref="IOfflineDeviceCodeCompiler"/>: CUDA's per-architecture cubins) and the binary tier is wanted.
    /// </summary>
    public async Task CompileProfileAsync(IExecutionProvider provider, DeviceProfile profile)
    {
        if (WantsDeviceCode && provider is IOfflineDeviceCodeCompiler offline && Safe(() => offline.CanCompileDeviceCodeFor(profile), _ => false))
        {
            await CompileProfileWithDeviceCodeAsync(provider, offline, profile).ConfigureAwait(false);
            return;
        }

        var (portable, elapsed) = await CompilePortableAsync(provider, profile, profile.Name).ConfigureAwait(false);
        _portable[portable.Id] = (portable, profile.Name);
        _results.Add(new DevicePrecompileResult(provider.Name, profile.Name, CodeSetSummary.Of(portable, null, elapsed), null,
            portable.IsEmpty ? "nothing to precompile" : "device code needs the device"));
        Report(provider.Name, profile.Name, PrecompileStage.Completed, $"{portable.Entries.Count} kernels");
    }

    /// <summary>
    /// The portable stage for a profile, where a profile the provider does not compile for or a compilation failure that is not the
    /// model's (missing compiler library, ...) is reported as skipped instead of failing the run.
    /// </summary>
    public async Task CompileProfileTargetAsync(IExecutionProvider provider, DeviceProfile profile)
    {
        _cancellationToken.ThrowIfCancellationRequested();
        if (!Safe(() => provider.CanCompileFor(profile), _ => false))
        {
            Skip(provider.Name, profile.Name, $"the {provider.Name} provider does not generate code for this profile");
            return;
        }

        try
        {
            await CompileProfileAsync(provider, profile).ConfigureAwait(false);
        }
        catch (Exception error) when (IsDeviceFailure(error))
        {
            Fail(provider.Name, profile.Name, $"failed: {error.Message}", error);
        }
    }

    /// <summary>
    /// Throws when a device or profile failed: for the calls that compile one target the caller asked for, which must not end as a
    /// quiet success with nothing stored.
    /// </summary>
    /// <exception cref="PackagePrecompileException">A device or profile failed.</exception>
    public void ThrowIfFailed()
    {
        if (_firstFailure is not null)
        {
            var failure = _skipped.First(s => s.Failed);
            throw new PackagePrecompileException($"Precompiling for {failure.Provider} {failure.Device} {failure.Reason}", _firstFailure);
        }
    }

    /// <summary>Writes the new sets into the package (one crash-safe append) and builds the report.</summary>
    public PackagePrecompileReport Store()
    {
        _cancellationToken.ThrowIfCancellationRequested();
        var stored = _source.CompilationCaches;
        var produced = new List<CodeSet>();
        if (StoresCode)
        {
            produced.AddRange(_portable.Values.Select(p => p.Set).Where(s => !s.IsEmpty));
        }

        produced.AddRange(_deviceCode.Values.Select(d => d.Set).Where(s => !s.IsEmpty));
        var write = produced.Where(set => !IsStored(set, stored)).ToList();
        var unchanged = produced.Except(write).Select(set => ArtifactDescriptor.Format(set.Descriptor)).ToList();
        foreach (var set in unchanged)
        {
            _options.Log?.Invoke($"Already stored: {set}");
        }

        var sets = WithStoredCode(write);
        if (write.Count > 0)
        {
            Report("", "", PrecompileStage.Writing, $"Writing {write.Count} artifact set(s) into {_path}");
            ModelPackage.AddArtifacts(_path, sets.Select(s => s.Set));
        }

        foreach (var (set, artifacts, kept) in sets)
        {
            _options.Log?.Invoke(kept == 0 ? $"Stored {set}" : $"Stored {set} with {kept} entries of the stored set kept ({artifacts.Entries.Count} in all)");
        }

        return new PackagePrecompileReport(_path, [.. _results], [.. _skipped], [.. write.Select(s => ArtifactDescriptor.Format(s.Descriptor))], unchanged,
            write.Sum(s => s.TotalBytes), new FileInfo(_path).Length, _stopwatch.Elapsed);
    }

    /// <summary>
    /// The artifact sets to write for <paramref name="write"/>. A portable (code-tier) set whose descriptor equals a stored set's keeps
    /// the stored entries it lacks (union, the new bytes win), so precompiling the same package for other load sizes (<c>--ctx</c>,
    /// <c>--slots</c>, other graphs) adds kernels instead of replacing them (#857): its entries are content addressed (<c>kernel/&lt;hash&gt;</c>
    /// of compiler, source, entry point, target and macros), so an entry of an earlier run is still correct. Device code keeps the replace
    /// semantics: single-blob sets (Metal's binary archive, Vulkan's pipeline cache) must hold one session's content (#736).
    /// </summary>
    private List<(CodeSet Code, CompilationCache Set, int Kept)> WithStoredCode(List<CodeSet> write)
    {
        var ids = write.Where(s => s is PortableCodeSet).Select(s => s.Id).ToHashSet(StringComparer.Ordinal);
        var stored = new Dictionary<string, CompilationCache>(StringComparer.Ordinal);
        if (ids.Count > 0)
        {
            // Oldest first: the last set with an id is the one a load reads.
            foreach (var set in ModelPackage.ReadArtifactSets(_path, ids.Contains))
            {
                stored[ArtifactDescriptor.Id(set.Descriptor)] = set;
            }
        }

        var result = new List<(CodeSet, CompilationCache, int)>();
        foreach (var code in write)
        {
            var artifacts = code.ToArtifactSet();
            int kept = 0;
            if (code is PortableCodeSet && stored.TryGetValue(code.Id, out var old))
            {
                foreach (var (key, data) in old.Entries)
                {
                    if (!code.Entries.ContainsKey(key))
                    {
                        artifacts.Put(key, data);
                        kept++;
                    }
                }
            }

            result.Add((code, artifacts, kept));
        }

        return result;
    }

    public void Dispose()
    {
        foreach (var resource in _source.OwnedResources)
        {
            resource.Dispose();
        }

        if (_temporaryCache is not null)
        {
            try
            {
                Directory.Delete(_temporaryCache, recursive: true);
            }
            catch (IOException)
            {
                // Best effort: a leftover temporary kernel cache only costs disk space.
            }
        }
    }

    private async Task CompileOpenedDeviceAsync(IExecutionProvider provider, IComputeDevice device)
    {
        string name = device.Info.Name;
        var codeTarget = device.ArtifactTargets.FirstOrDefault(t => t.Tier == ArtifactTiers.Code);
        var profile = device.CreateProfile();
        PortableCodeSet portable;
        CodeSetSummary? portableSummary;
        if (codeTarget is not null && _portable.TryGetValue(codeTarget.Id, out var shared))
        {
            portable = shared.Set;
            portableSummary = CodeSetSummary.Of(portable, shared.Device, TimeSpan.Zero);
        }
        else
        {
            var (compiled, elapsed) = await CompilePortableAsync(provider, profile, name).ConfigureAwait(false);
            portable = compiled;
            portableSummary = CodeSetSummary.Of(portable, null, elapsed);
            if (!portable.IsEmpty)
            {
                _portable[portable.Id] = (portable, name);
            }
        }

        var identity = CompilationArtifacts.DeviceCodeIdentity(device);
        CodeSetSummary? deviceSummary = null;
        if (!WantsDeviceCode)
        {
            deviceSummary = null;
        }
        else if (identity.Length > 0 && _deviceCode.TryGetValue(identity, out var sharedCode))
        {
            deviceSummary = CodeSetSummary.Of(sharedCode.Set, sharedCode.Device, TimeSpan.Zero);
        }
        else
        {
            Report(provider.Name, name, PrecompileStage.DeviceSpecific, $"Compiling device code for {name}");
            var stopwatch = Stopwatch.StartNew();
            var deviceCode = await provider.CompileDeviceSpecificAsync(device, portable, _cancellationToken).ConfigureAwait(false);
            deviceSummary = CodeSetSummary.Of(deviceCode, null, stopwatch.Elapsed);
            if (identity.Length > 0 && !deviceCode.IsEmpty)
            {
                _deviceCode[identity] = (deviceCode, name);
            }
        }

        bool nothing = portable.IsEmpty && (deviceSummary is null || deviceSummary.Entries == 0);
        string? note = nothing ? (provider.PortableCodeFormat is null ? "nothing to precompile (kernels are built into the provider)" : "nothing to precompile") : null;
        _results.Add(new DevicePrecompileResult(provider.Name, name, portable.IsEmpty ? null : portableSummary,
            deviceSummary is null || deviceSummary.Entries == 0 ? null : deviceSummary, note));
        Report(provider.Name, name, nothing ? PrecompileStage.Skipped : PrecompileStage.Completed, note ?? Summary(portableSummary, deviceSummary));
    }

    /// <summary>Both stages for a profile in one pass (<see cref="IOfflineDeviceCodeCompiler.CompileWithDeviceCodeAsync"/>).</summary>
    private async Task CompileProfileWithDeviceCodeAsync(IExecutionProvider provider, IOfflineDeviceCodeCompiler offline, DeviceProfile profile)
    {
        Report(provider.Name, profile.Name, PrecompileStage.Portable,
            $"Generating {provider.PortableCodeFormat ?? "portable code"} and device code for {profile.Name}");
        var request = PortableRequest(provider, profile, profile.Name);
        var stopwatch = Stopwatch.StartNew();
        var sets = await offline.CompileWithDeviceCodeAsync(request, _cancellationToken).ConfigureAwait(false);
        var elapsed = stopwatch.Elapsed;
        _portable[sets.Portable.Id] = (sets.Portable, profile.Name);
        if (!sets.DeviceCode.IsEmpty)
        {
            _deviceCode[sets.DeviceCode.Id] = (sets.DeviceCode, profile.Name);
        }

        var portableSummary = CodeSetSummary.Of(sets.Portable, null, elapsed);
        var deviceSummary = sets.DeviceCode.IsEmpty ? null : CodeSetSummary.Of(sets.DeviceCode, null, elapsed);
        bool nothing = sets.Portable.IsEmpty && deviceSummary is null;
        string? note = nothing ? "nothing to precompile" : deviceSummary is null ? "no device code for this profile" : null;
        _results.Add(new DevicePrecompileResult(provider.Name, profile.Name, portableSummary, deviceSummary, note));
        Report(provider.Name, profile.Name, nothing ? PrecompileStage.Skipped : PrecompileStage.Completed, nothing ? "nothing to precompile" : Summary(portableSummary, deviceSummary));
    }

    private async Task<(PortableCodeSet Set, TimeSpan Elapsed)> CompilePortableAsync(IExecutionProvider provider, DeviceProfile? profile, string device)
    {
        Report(provider.Name, device, PrecompileStage.Portable, $"Generating {provider.PortableCodeFormat ?? "portable code"} for {device}");
        var request = PortableRequest(provider, profile, device);
        var stopwatch = Stopwatch.StartNew();
        var set = await provider.CompilePortableAsync(request, _cancellationToken).ConfigureAwait(false);
        return (set, stopwatch.Elapsed);
    }

    /// <summary>The request of the portable stage: the model's compilation for <paramref name="profile"/>, reporting its kernels.</summary>
    private PortableCompilationRequest PortableRequest(IExecutionProvider provider, DeviceProfile? profile, string device)
    {
        var kernels = new ForwardingProgress(kernelProgress =>
        {
            _options.Progress?.Report(kernelProgress);
            Report(provider.Name, device, PrecompileStage.Portable, kernelProgress.Stage.ToString(), kernelProgress);
        });
        var compilation = new ModelCompilation(_path, _source.Definition!, _options.WithProgress(kernels));
        var request = new PortableCompilationRequest(profile, compilation.Workload)
        {
            Stored = _source.CompilationCaches,
            DeviceOptions = DeviceOptions(includeCache: true),
        };
        return request;
    }

    /// <summary>
    /// Whether the package already holds <paramref name="set"/>: everything was served from the stored sets, or the newest stored set
    /// with the same descriptor has every entry with the same bytes. Keys alone are not enough: portable code is content addressed
    /// (<c>kernel/&lt;hash&gt;</c>), but device code such as Metal's binary archive or Vulkan's pipeline cache keeps one key whose content
    /// changes with the session's options, graphs and kernels (#736). Writing a device set replaces the stored set with its descriptor id; a
    /// portable set is merged with it (<see cref="WithStoredCode"/>).
    /// </summary>
    private static bool IsStored(CodeSet set, ICompilationCacheStore? stored)
    {
        if (set is PortableCodeSet && set.ReusedEntries == set.Entries.Count)
        {
            return true;
        }

        var match = stored?.ArtifactSets.FirstOrDefault(s => ArtifactDescriptor.Id(s.Descriptor) == set.Id);
        return match is not null
            && set.Entries.All(entry => match.Entries.TryGet(entry.Key, out var data) && data.Span.SequenceEqual(entry.Value.Span));
    }

    private DeviceOptions DeviceOptions(bool includeCache)
    {
        var options = new DeviceOptions { KernelCacheDirectory = includeCache ? _temporaryCache : null, Storage = _options.Storage };
        foreach (var feature in _options.DisabledFeatures)
        {
            options.DisabledFeatures.Add(feature);
        }

        return options;
    }

    private void Skip(string provider, string device, string reason)
    {
        _skipped.Add(new SkippedProvider(provider, device, reason));
        _options.Log?.Invoke(device.Length == 0 ? $"Skipped {provider}: {reason}" : $"Skipped {provider} {device}: {reason}");
        Report(provider, device, PrecompileStage.Skipped, reason);
    }

    /// <summary>A device or profile whose compilation failed: reported as a failure (<see cref="SkippedProvider.Failed"/>), with the error in the log.</summary>
    private void Fail(string provider, string device, string reason, Exception error)
    {
        _firstFailure ??= error;
        _skipped.Add(new SkippedProvider(provider, device, reason) { Failed = true });
        _options.Log?.Invoke($"Failed {provider} {device}: {reason}");
        _options.Log?.Invoke(error.ToString());
        Report(provider, device, PrecompileStage.Failed, reason);
    }

    private void Report(string provider, string device, PrecompileStage stage, string message, LoadProgress? kernels = null)
        => _progress?.Report(new PrecompileProgress(provider, device, stage, message, kernels));

    private static string Summary(CodeSetSummary? portable, CodeSetSummary? device)
    {
        var parts = new List<string>();
        if (portable is not null && portable.Entries > 0)
        {
            parts.Add($"{portable.Entries} {portable.Kind} kernels{(portable.SharedWith is null ? "" : $" (shared with {portable.SharedWith})")}");
        }

        if (device is not null && device.Entries > 0)
        {
            parts.Add($"{device.Kind} {device.Entries} entries{(device.SharedWith is null ? "" : $" (shared with {device.SharedWith})")}");
        }

        return string.Join(", ", parts);
    }

    /// <summary>Failures that only affect one device or provider (driver errors), as opposed to model errors and cancellation.</summary>
    private static bool IsDeviceFailure(Exception error)
        => error is not (OperationCanceledException or MissingSymbolBoundException or OutOfMemoryException);

    private static T Safe<T>(Func<T> query, Func<string, T> onError)
    {
        try
        {
            return query();
        }
        catch (Exception error) when (IsDeviceFailure(error))
        {
            return onError(error.Message);
        }
    }
}
